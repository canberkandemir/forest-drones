# Progress

Completed **Final Publication Benchmark & Architecture Summary — Minimalist 4-Page Monochrome LaTeX PDF (Through Stage 11.12I / `33ddd6f`)** on 2026-12-25 (**documentation & visualization only; zero references, zero personal/supervisor wording, zero new training, inference, architecture search, W&B runs, protected `TEST` access, or winner promotion**). Refined via deterministic generator [`scripts/build_final_publication_summary_latex.py`](scripts/build_final_publication_summary_latex.py) with **`Tectonic 0.17.0`**: **`4` A4 pages** (`595.28 × 841.89` pts, `66,350` bytes pure vector), **`0` LaTeX warnings / overfull / underfull / missing characters**, **`0` references / citations**, **`7` `booktabs` tables** (Page 1: single-model & distillation; Page 2: fusions & `6` selected profiles) + **`2` sequential black-box TikZ diagram sheets** (Pages 3–4: all `12` architectures), **6/6 exact anchor profile checks**, and **100% identical independent rebuild from `Editable_LaTeX.zip`** (`16` source files, SHA-256 `147886f334e8...`). Visually inspected all 4 pages; fixed minor TikZ orthogonal arrow-elbow alignments in diagrams `7–12` on Page 4 before final verification (`pdf_sha=3725cc1c36f8...`). Verified byte-identical preservation of all **`19` workbooks** (`Stage 11.12I` `165`-sheet `14ea8284...`), bibs (`225/237` preserved in repo), and historical PDFs. Local PDF/ZIP stay outside Git; sanitized provenance, manifest, and validation report live in [`docs/publication/final_summary/`](docs/publication/final_summary/README.md). **Stopped cleanly before Stage `11.13`.**

Completed **Stage 11.12I — Final Publication Benchmark, Architecture Selection & Research Closure** on 2026-12-24 (pure CPU-only consolidation, `4.66 s`, **zero retraining, zero new inference, zero architecture search, zero protected `TEST` access**, live online W&B [`orju0shv`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/orju0shv) `online_ok`; **`frozen_winner_changed = false`**). Verified all **`18` preserved workbooks** byte-identically (`116-sheet` through `156`-sheet `Stage 11.12H`), all **`16` fixed checkpoints** SHA-256 (`10` base/backbone/RGB + `6` `Arm 3` `O1–O6`), and bibliographies (`225/237`). Programmatically consolidated **`39` master systems** across **`10` families**, **`9` within-budget (`≤0.425 FP/image`) operational profiles**, **`3` explicit Pareto frontiers (`10` points)**, **`16` curated Holm/exact contrasts** (`12` Tier A exploratory dev / `2` Tier B exact NS `n=6` / `2` Tier C NS), and **`14` negative/limitation records (`NEG-01..NEG-14`)**. **Key outcome:** Retain **`DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, a64) + MR-25`** as frozen primary AOS thermal SAR winner (`R25m=0.9844, FROC25=0.9948, FP=0.3333, emp=0.0, 22.39 ms`); optional specialists (`11.12F E12a`, `11.12G E11a`, `11.12G E9a`, `11.12D Arm 3`, `11.12C E4a`, `11.12B E6a/b`, `11.12H E3`) await explicit approval. Deliverables: [`stage_11_12i_final_closure_report.md`](docs/publication/stage_11_12i_final_closure_report.md), `docs/publication/stage_11_12i/` (`9` CSVs + summary JSON + `supervisor_final_selection_brief.md` + `manuscript_preparation_checklist.md`), `165`-sheet `LogXY_Publication_Benchmark_Stage11_12I.xlsx` (`14ea8284...`), `6` visually verified monochrome-safe 300-DPI PNGs, and updated `davide_results_brief.md` + `claim_traceability_matrix.csv` (`C01–C34`: `15/15/4`). **Stopped cleanly before Stage `11.13` (no manuscript drafted or submitted).**

Completed **Stage 11.12H — SAT-Distilled ViT-S and ConvNeXt-Tiny Complementary Thermal Fusion** on 2026-12-24 (Apple M4 MPS exact FP32, `98.94 s`, **zero retraining**, strict out-of-fold Arm 3 `O1–O6` on AOS & rep `O6` on IR/POP, live online W&B [`5a8skocq`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/5a8skocq) `online_ok`; **zero protected `TEST` access, `frozen_winner_changed = false`**). Verified all **`17` preserved workbooks**, **`8` fixed decoder checkpoints** + `2` backbones SHA-256, bibliographies (`225/237`), `10/10` FP32 spatial alignment checks (`0.0 px`), and exact baselines (`IR Orig 0.9550/0.7938, Arm 3 0.9617/0.8488/0.3800, CNX 0.9400/0.8265/0.2800, E2 0.9567/0.8344/0.2200`; `AOS Orig 0.9844/0.3143, Arm 3 0.9375/0.6111, CNX 0.9688/0.1141`). **Key findings (`94` Holm tests, `33` sig):** (1) **IR `val600` (primary):** `E3 50/50` cuts `Arm 3` `FP50` **`0.3800→0.2833 (−0.0967, −58 FPs, p_holm=0.0028)`** with `AP75=0.8443` / `F1=0.8550` / `R50=0.9583` (NS); `E4 (w=0.80)` preserves exact `R50=0.9617, R50_small=1.0, R70=0.8857, R100=0.8776, AP75=0.8480` at **`FP50=0.3083 (−0.0717, p_holm=0.0028)`**; `E9 CTRL` halves `FP50` (`0.1933`) with minor NS recall drop (`0.9517, p_holm=0.2212`; `−1/84` small, `−2 R70`, `−2 R100`). However, **`11.12B E2` stays cleaner on IR `FP50` (`0.2200 vs 0.2833, p_holm=0.0016`)** and `11.12C E4a/E7c` leads IR recall/ranked AP. (2) **AOS `40-vp`:** `E11a/b` recover `R25m` (`0.9375→0.9635/0.9688, emp=0.0`) **but ConvNeXt degrades `AP50` (`0.6111→0.3007–0.4131, 0/6, p_holm=0.0024`)**; `E11h/E12e` breach `0.425` with `empty_FP=0.20–0.25`. (3) **`POP dev200`:** `E3` significantly beats BOTH `Arm 3` (`−0.855 FP50, p_holm=0.0012`) and `11.12B E2` (`+2.54 pp R50, −0.250 FP50, p_holm=0.0012`) under ZS `a64` (`all >0.425`); only standalone `CNX` meets `0.425` after `cal200` recal (`0.3150`). (4) **Honest heterogeneous compute (no sharing possible):** `22.96 ms` Arm 3, `20.11 ms` CNX, **`42.70 ms` dual (`+85.9%`, `55.25M`)**, `E10a SelAct` `28.29 ms` IR (`26.5%` act, `1.52×`) / `33.73 ms` AOS (`53.5%`, `1.28×`). Deliverables: [`stage_11_12h_sat_convnext_fusion_report.md`](docs/publication/stage_11_12h_sat_convnext_fusion_report.md), `docs/publication/stage_11_12h/` (`9` CSVs + JSON), `156`-sheet `LogXY_Publication_Benchmark_Stage11_12H.xlsx` (`8e758bff...`), `8` visually verified PNGs, and `claim_traceability_matrix.csv` (`C01–C32`: `14/14/4`). **Stopped awaiting researcher approval before Stages `11.12I` and `11.13`.**

Completed **Stage 11.12G — SAT-Distilled Thermal and RGB LoRA FCOS Geometric Multi-View Fusion** on 2026-12-24 (Apple M4 MPS exact FP32, `68.06 s`, **zero retraining**, strict out-of-fold Arm 3 checkpoints on **both** datasets, live online W&B [`nvznbekn`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/nvznbekn) `online_ok`; **zero protected `TEST` access, `frozen_winner_changed = false`**). Verified all **`16` preserved workbooks**, **`9` fixed checkpoints** SHA-256, bibliographies (`225/237`), `4/4` registration checks (`564` views, `40` integrals, `0.0 px` thermal FP32 alignment, `432/432` Slice A label parity), and exact baselines (`E1 0.9844/0.3143`, `E2 0.9375/0.6111`, `E3 MR-28 0.9896/0.5558/0.3333`, `E4 0.9896/0.5847/0.4000`). **Key findings (`114` Holm tests, `37` sig):** (1) **SAT distillation boosts matched `P2b/P2a` localization:** `E5−E3 +0.1819 AP50`, `E6−E4 +0.1500 AP50`, `E10a−E10c +0.1973 AP50` (`6/6, p_exact=0.03125, p_holm=0.0012–0.0016`), but **not** `P1 Pre-MV LocRef` (`E7b−E7ref −0.1270, p_holm=0.0012`). (2) **RGB rescue alone does not recover standalone Arm 3 recall** (`E5=0.9323 vs E2=0.9375`); **tri-branch `E11a` (`11.12F E12a + RGB LoRA Rescue`)** restores **`R25m=0.9844 / R25M=0.9849`**, jumps to **`R50=0.8554 / AP50=0.7126`** (`+0.1568` vs `E3 MR-28, p_holm=0.0016`; `+0.1015` vs `E2 Arm 3, p_holm=0.0132`; `FP25=0.3667, emp=0.0`), at `+50.3%` shared-BB latency (`33.64 ms`). (3) **`E9a [P1 F→MV]: Arm 3+LoRA R`** sets a new **budget-compliant localization record (`AP=0.3192, AP50=0.8630, AP75=0.1427, R50=0.8734, FROC50=0.8177, FP25=0.4000, emp=0.0`, `R25m=0.9479`)**. (4) **Separate Dataset A (`6382373` Slice A, `432` pairs):** `E5` (`0.6825/0.5783`) and `E11a` (`0.6071/0.5978`) beat `E1` (`0.2952`) and `E3` (`0.5213`) on `AP50` (`emp=0.64–0.83` on single integrals). (5) **Negative findings:** `E9b P1 WBF` collapses (`R25m=0.1875`), `CTRL Strict AND` collapses (`0.1302`), `LoRA vs Frozen` NS (`p_holm=0.508`). Deliverables: [`stage_11_12g_sat_rgb_lora_fusion_report.md`](docs/publication/stage_11_12g_sat_rgb_lora_fusion_report.md), `docs/publication/stage_11_12g/` (`9` CSVs + JSON), `147`-sheet `LogXY_Publication_Benchmark_Stage11_12G.xlsx` (`7a999369...`), `8` visually verified PNGs, and `claim_traceability_matrix.csv` (`C01–C30`: `13/13/4`). **Stopped awaiting researcher approval before Stages `11.12H–11.12I` and `11.13`.**

Completed **Stage 11.12F — Original ViT-S and SAT-Distilled ViT-S Recall–Localization Complementary Fusion** on 2026-12-24 (Apple M4 MPS exact FP32, `108.36 s`, **zero retraining**, strict out-of-fold Arm 3 checkpoints `O1–O6`, live online W&B [`m1prrpjx`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/m1prrpjx) `online_ok`; **zero protected `TEST` access, `frozen_winner_changed = false`**). Verified all **`15` preserved workbooks** byte-identically, all **`7` fixed checkpoints** SHA-256 (`16C.7` + 6 OOF Arm 3 folds), bibliographies (`225/237`), and exact baseline reproduction on `IR val600` (`E1 0.9550/0.7938`, `E2 0.9617/0.8488`; FG `≥0.30`: `1.68%` vs `0.60%`) and `AOS 40-vp` (`E1 0.9844m/0.3143`, `E2 0.9375m/0.6111`). **Principal hypothesis `E12a [MV→Ref]` (strict 5-scene nested LOSO):** preserves **exact** AOS `R25m=0.9844` (`R25M=0.9750, FROC25=0.9948, 0` TPs gained/`0` lost across `477/658` refined boxes, `27` safety-guard rejected), boosts **`R50` `0.5513→0.7522 (+20.09 pp, beating E2 0.7187)`**, **`AP50` `0.3143→0.5773 (+0.2630, 5/1/0 scenes, p_exact=0.0625, p_holm=0.0044)`**, **`FROC50` `0.0885→0.3177`**, and keeps **`FP25=0.3333, empty_FP=0.0000`** (`vs E2: R25 +4.77 pp scene p_holm=0.0084 / +4.94 pp vp p_holm=0.0012; AP50 −0.0256 NS p_holm=0.0696`). Per-view **`E12b [PV→MR25]`** loses `5` TPs (`R25m=0.9583`), proving post-consensus refinement (`Order 2`) is essential. **New thermal-only AOS Pareto frontier (`≤0.425 FP, emp=0.0`):** `E10a NMS` (`0.9896/0.4794`, matching RGB–T `MR-28 B P2b` recall), `E12a` (`0.9844/0.5773`), and `E9b Prob Max` (`0.9531/0.6597, R50=0.7840`). **Honest overhead (never zero):** single `22.39 ms`, shared-backbone dual-decoder **`31.45 ms` (`+40.5%`, `1.427×` vs indep)**, independent 2-model **`44.87 ms` (`+100.4%`)**. **IR `val600`:** `E4 WBF` (`0.9633/0.8451/0.3000`), `E6 LocRef` (`0.9650/0.8248/0.2967`), `E12` cuts `Arm 3` `FP50` `0.3800→0.3033 (p_holm=0.0028)`; `E7b Max` (`0.9700/0.8611`) exceeds budget (`FP50=0.4333`). **POP `dev200`:** shift unsolved (`all >0.425`), though `E2` beats `E1` ZS (`+3.42 pp R50, −0.785 FP50, p_holm=0.0016`). Deliverables: [`stage_11_12f_vits_sat_distill_fusion_report.md`](docs/publication/stage_11_12f_vits_sat_distill_fusion_report.md), `docs/publication/stage_11_12f/` (`9` CSVs + summary JSON), `138`-sheet `LogXY_Publication_Benchmark_Stage11_12F.xlsx` (`a4c66a23...`), `8` visually verified PNGs, and updated `claim_traceability_matrix.csv` (`C01–C28`: `12/12/4`). **Stopped awaiting researcher approval before Stages `11.12G–11.12I` and `11.13`.**

Completed **Stage 11.12E — Combined Architecture Benchmark and Final Publication Model Selection** on 2026-12-24 (CPU-only consolidation, `9.69 s`, **zero retraining, zero new inference, zero protected `TEST` access**, live online W&B [`pyj4xjr2`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pyj4xjr2) `online_ok`; **`frozen_winner_changed = false`**). Verified all **`14` preserved workbooks** byte-identically, all **`9` fixed checkpoints** SHA-256 on disk, and bibliographies (`225/237`). Programmatically consolidated **`23` systems** across all `7` architecture families (`16C.7`, `MR-25`, `MR-28`, `11.12A–11.12D`), **`8` operational profiles**, **`61` consolidated Holm–Bonferroni contrasts**, and **`10` negative/trade-off findings (`NEG-01..NEG-10`)**. **Final decisions:** Retain **`ViT-S/16 Web + Dino U-Net (16C.7, a64) + MR-25`** as frozen primary AOS thermal SAR winner (`FROC25=0.9948, R25m=0.9844, FP25=0.3333, emp=0.0000`); list `11.12D Arm 3` (`0`-overhead AOS `AP50=0.6111, IR R50=0.9617/frag=8`), `11.12C E4a` (IR `R50=0.9733, FP50=0.2883`), `11.12B E6a/b` (IR `FP50=0.2200, AP75=0.8344`), `11.12C E10a SelAct` (`1.75×` AOS speedup), and `MR-28 B P2b` (RGB–T `R25m=0.9896`) as optional promotions awaiting explicit approval. Deliverables: [`stage_11_12e_final_model_selection_report.md`](docs/publication/stage_11_12e_final_model_selection_report.md), `docs/publication/stage_11_12e/` (`8` CSVs + summary JSON + brief + checklist), `129`-sheet `LogXY_Publication_Benchmark_Stage11_12E.xlsx` (`920f11bb...`), `6` visually verified PNGs, and updated `davide_results_brief.md` + `claim_traceability_matrix.csv` (`C01–C26`: `11/11/4`). **Stopped awaiting researcher approval before Stage 11.13.**

Completed **Stage 11.12D — Satellite-Pretrained Cross-Modal Teacher–Student Distillation for AOS** on 2026-12-24 (Apple M4 MPS exact FP32 at `256×320`, `26` main + `4` multi-seed `O6` checkpoints, online W&B training curves [`fyb19zjq`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/fyb19zjq) + eval run [`1r8c83fa`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/1r8c83fa); **zero protected `TEST` access, `frozen_winner_changed = false`**). Implemented non-invasive training-only `CrossDimDistillationBridge` (`87,520` pyramid + `532,480` semantic = `620,000` params, **`0` inference overhead**; `dino_unet.py` untouched) distilling frozen `ViT-L/16 SAT-493M` (`c64d1454...`, SAT norm) & matched `ViT-L/16 Web` control (`306ebcc7...`, ImageNet norm) from sharp `R0_single_view` LWIR into `ViT-S/16 Web` students across `10` `MR-18C` modes (`6`-fold zero-leakage scene-disjoint LOSO `O1..O6`, `250` pairs/fold; `75` paired bootstrap/exact-sign-flip Holm–Bonferroni tests, `36` significant). **Key verified findings:** (1) **AOS `40-vp` localization breakthrough:** **`Arm 3 (SAT→ViT-S FG-aware Feat+Sem KD)`** boosts strict **`AP50` to `0.6111`** (`+0.3873` vs `Arm 0`, `+0.5051` vs `Arm 1`, `+0.3263` vs `Arm 6 Web Ctrl`, `+0.2945` vs `16C.7`; **`6/6` scenes, `p_exact=0.03125, p_holm=0.0012–0.0016`**), lifts `LOSO R50` to **`0.7187`**, `FROC50=0.3698`, and keeps `empty_FP=0.0000 / FP25=0.3333`. (2) **IR `val600` recall collapse eliminated:** `Arm 3` restores `R50=0.9617` (`+3.83 pp` vs `Arm 1, p_holm=0.0016`; `+2.00 pp` vs uniform `Arm 3u, p_holm=0.0016`), `AP75=0.8488`, `frag=8` (`FP50=0.3800 ≤ 0.425`), whereas `Arm 6 Web Ctrl` violates budget (`FP50=0.4983`, `Arm3−Arm6 = −0.1183, p_holm=0.0016`). (3) **Honest trade-offs:** `Arm 3` trails `16C.7` on primary AOS `R25` (`0.9375 vs 0.9844`, `vp p_holm=0.0016`) and Tier 2 synthetic `vis_BIoU` (`0.1462 vs 0.1975`, zero real pixel masks); `Arm 4` `O6 AP50` shows 3-seed variance (`0.3173 ± 0.2271` vs `Arm 6 0.0871 ± 0.0418`). Deliverables: [`stage_11_12d_sat_cross_modal_distill_report.md`](docs/publication/stage_11_12d_sat_cross_modal_distill_report.md), `docs/publication/stage_11_12d/` (`10` CSVs + JSON), `121`-sheet `LogXY_Publication_Benchmark_Stage11_12D.xlsx` (`4db208f0...`; all `13` prior workbooks & bibs `225/237` preserved), and `8` visually verified PNGs. **Stopped awaiting researcher approval before Stage 11.12E.**

Completed **Stage 11.12C — Satellite-Pretrained ViT-L and ViT-S Complementary Thermal Ensemble** on 2026-12-24 (Apple M4 MPS exact FP32 probability maps, `192.14 s`, zero retraining, online W&B [`t60v6wbb`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/t60v6wbb); **zero protected `TEST` access, `frozen_winner_changed = false`**). Verified SHA-256 hashes & official model-specific normalization across `ViT-S/16 Web 16C.7` (`2fede9b9...`, ImageNet), `ViT-L/16 SAT-493M 11.2` (`c64d1454...`, SAT norm), and mandatory matched control `ViT-L/16 Web 11.3` (`306ebcc7...`, ImageNet). Executed all 10 controlled experiments at matched `a64` across `ForestPersonsIR val600` (`18` arms), `AOS Zenodo 4024677` (`40` non-TEST vps, 6-fold LOSO, `21` arms), and `POP dev200` (`36` arms; `B=5,000` paired bootstrap + exact sign-flip + Holm–Bonferroni across `116` tests, `33` significant). **Key verified findings:** (1) **IR `val600` (satellite pretraining beats Web control):** **`E4a WBF ViT-S + SAT (w=0.40)`** improves `R50` (`0.9550→0.9733, p_holm=0.0060`) AND cuts `FP50` (`0.3067→0.2883, p_holm=0.0048`) while lifting `AP50=0.9566 / AP75=0.8223` — and significantly beats `E4b Web` (`+1.50 pp R50, −0.0150 FP50, p_holm=0.0312`); `E7c Prob-Max SAT` hits `R50=0.9817 / AP=0.7203 / AP75=0.8556` (`FP50=0.3767`). (2) **AOS `40-vp`:** `SAT` ensembles significantly beat `Web` controls on `AP50` across all 3 direct pairs (`E8b/E8d/E9c: +0.1222–0.1478, 6/6 scenes, p_exact=0.03125, p_holm=0.0020`), and descriptive `E8c Prob-Max SAT` jumps to **`AP50=0.5007 / FROC50=0.2292`** (`empty_FP=0.0000, FP25=0.3667`, trade-off `R25m 0.9844→0.9531`); **no** ensemble beats frozen `ViT-S` on `R25/FP25` (`p_exact=0.25–1.00`). (3) **Exp 10 Selective Activation:** skips `54.5%` of AOS views (`45.5%` act, **`1.75×` faster** `89.5 vs 156.4 ms`, `R25m=0.9844, empty_FP=0.0000, FP25=0.4000`), `26.3%` on IR (`1.28×`), and `11.5%` on POP (`1.11×`). Deliverables: [`stage_11_12c_vitl_sat_vits_ensemble_report.md`](docs/publication/stage_11_12c_vitl_sat_vits_ensemble_report.md), `docs/publication/stage_11_12c/` (`9` CSVs + JSON), `111`-sheet `LogXY_Publication_Benchmark_Stage11_12C.xlsx` (`9d710e16...`; all `12` prior workbooks & bibs `225/237` preserved), and `8` visually verified PNGs. **Stopped awaiting researcher approval before Stage 11.12D.**

Completed **Stage 11.12B — ConvNeXt-Tiny + ViT-S Complementary Thermal Detection Fusion** on 2026-12-24 (Apple M4 MPS exact FP32 probability maps, `64.71 s`, zero retraining, online W&B [`lajp2xp0`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/lajp2xp0); **zero protected `TEST` access, `frozen_winner_changed = false`**). Reused SHA-256-verified `ViT-S/16 Web 16C.7` (`2fede9b9...`) and `ConvNeXt-Tiny Web 11.5` (`8e5d72e2...`), verified exact `256×320` `float32` spatial alignment (`0.0 px` offset) across all 5 splits, and executed all 10 controlled experiments (`E1–E10 CTRL`) on `ForestPersonsIR val600` (`cal100` weights), `AOS Zenodo 4024677` (`40` non-TEST vps, 6-fold LOSO, `Order 1 Fuse→MV` vs `Order 2 MV→Fuse`), and authorized `POP dev200` (`ZS a64` + `cal200` recal; `B=5,000` paired bootstrap + exact sign-flip + Holm–Bonferroni across `80` tests, `23` Holm-significant). **Key verified findings:** (1) **IR `val600`:** **`E6a/E6b` (50/50 FP32 Prob Blend)** cuts `FP50` by `−0.0867` (`0.3067→0.2200, p_holm=0.0032`), keeps recall (`0.9567 vs 0.9550, p_holm=1.000`), and lifts `AP75` (`0.7938→0.8344, +4.06 pp`) & `F1@50` (`0.8445→0.8790`); `E6d (Prob Max)` hits highest `R50=0.9633 / AP50=0.9496 / AP75=0.8459` at `FP50=0.3933`; unlike cross-modal RGB–thermal strict-AND (`11.12A`), same-modality thermal–thermal `E10 CTRL` preserves IR recall (`0.9567`) while halving `FP50` (`0.1550, p_holm=0.0032`). (2) **AOS `40-vp`:** exact `E1 ViT-S` verified (`FROC25=0.9948, micro=0.9844, macro=0.9750, FP25=0.3333, empty=0.0000`); **no** fusion arm beats `ViT-S` on `R25/FP25/F1` (`p_exact=0.50–1.00`), every variant lowers pooled `AP50` (`0.3143→0.1349–0.2932`), and `E9b2 (Geom-Mean)` triggers unsafe `empty_FP=0.2500` (`F10=1.00`). (3) **`POP dev200`:** `E6b` cuts ZS `FP50` `2.90→1.51 (p_holm=0.0020)` with `+0.0150 R50 (p_holm=0.0024)`; only standalone `ConvNeXt-Tiny` meets `≤0.425` after `cal200` recal (`FP50=0.3150`). Deliverables: [`stage_11_12b_convnext_vits_fusion_report.md`](docs/publication/stage_11_12b_convnext_vits_fusion_report.md), `docs/publication/stage_11_12b/` (`9` CSVs + JSON), `102`-sheet `LogXY_Publication_Benchmark_Stage11_12B.xlsx` (`30a19c41...`; all `11` prior workbooks & bibs `225/237` preserved), and `8` visually verified PNGs. **Stopped awaiting researcher approval before Stage 11.12C.**

Extended the **Publication Research Roadmap** on 2026-12-24 with the controlled architecture-combination track **Stages `11.12A–11.12E`** (**documentation/governance only; zero new experiments, training, inference, or protected `TEST` access**). Gates recorded in [`PUBLICATION_RESEARCH_ROADMAP.md`](docs/publication/PUBLICATION_RESEARCH_ROADMAP.md), [`publication_research_roadmap.csv`](docs/publication/publication_research_roadmap.csv), [`publication_experiment_plan.csv`](docs/publication/publication_experiment_plan.csv), [`experiments.csv`](docs/experiment_registry/experiments.csv), and [`research-continuation.md`](.claude/skills/logxy-cluster/references/research-continuation.md): **`11.12A`** (*DINOvTree-Assisted RGB–Thermal Geometric Fusion*) = **`COMPLETED_AWAITING_APPROVAL`** (current authorized investigation, `8c04816`, W&B [`pjph63cd`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pjph63cd)); **`11.12B`** (*ConvNeXt-Tiny + ViT-S Complementary Fusion*), **`11.12C`** (*ViT-L SAT-493M + ViT-S Thermal Ensemble*), **`11.12D`** (*ViT-L SAT-493M + Cross-Modal Distillation*), and **`11.12E`** (*Combined Architecture Benchmark and Final Selection*) = **`PLANNED` (awaiting individual approval)**; **`11.13`** (*Submission and Peer Review*) = **`PLANNED` (submission pending final review)**. Frozen winner (`vits16_pseudo_16c7, min_area=64`), all `11` workbooks, checkpoints, and bibliographies (`225/237`) remain untouched. **Stopped awaiting individual stage approval.**

Completed **Stage 11.12A — DINOvTree-Assisted RGB–Thermal Geometric Multi-View Fusion** on 2026-12-24 (Apple M4 MPS FP32, `56.9 s` reusing cached FP32 `.npz` maps, online W&B [`pjph63cd`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pjph63cd); **zero retraining, zero protected `TEST` access, `frozen_winner_changed = false`**). Verified exact frozen thermal baseline `A` under **both** conventions (`FROC25=0.9948`, `LOSO_R25_micro[a64]=0.9844`, `LOSO_R25_macro[ref]=0.9750`, `FP25=0.3333`, `empty_FP=0.0000`). Evaluated Systems `A–I`, unimodal thermal + 4 RGB branches, both fusion orders (`MV→MM P2b/P2a` vs `MM→MV P1` vs `P3 Joint`), leak-free dev-fold-tuned `I1/I2/I3` confidence/probmap refinement, separate Dataset A (`Zenodo 6382373` Slice A, `432` pairs), and unpaired auxiliary `RGB eval200` / `IR val600` preservation (`B=5,000` paired bootstrap + exact sign-flip + Holm–Bonferroni, `84` tests). **Key verdict:** DINOvTree-B QT does **not** beat frozen `A` on recall/FP (`E−A: +1 TP, +1 FP, p_holm=1.000`; `I1–I3: 0` net FP cut), trails `B: LoRA FCOS` on AOS `AP50` (`0.3492 vs 0.5558, p_exact=0.03125, p_holm=0.0008`) due to RGB box-mask blob merging, and `CTRL_strict_and` collapses recall (`0.9844→0.1615, p_holm=0.0028`). Deliverables: [`stage_11_12a_dinovtree_multiview_fusion_report.md`](docs/publication/stage_11_12a_dinovtree_multiview_fusion_report.md), `docs/publication/stage_11_12a/` (`10` CSVs + JSON), `94`-sheet `LogXY_Publication_Benchmark_Stage11_12A.xlsx`, `8` visually verified PNGs. All `10` prior workbooks & bibs (`225/237`) untouched. **Stopped awaiting researcher review before Stage 11.13.**

Completed **Stage 11.12 — Close Remaining Davide Action Items (Zero Lock Breach)** on 2026-12-24 (**zero lock breach, zero LaTeX/prose, zero fabricated GPU runs**). Resolved **`SAT-439M` → `SAT-493M`** (`facebook/dinov3-vitl16-pretrain-sat493m`, `SHA-256: 4e6356d9...`, `verified`; `vit7b16-sat493m` gated ~7B flagged `pending_gpu_check`) in [`meta_sat_weight_audit.csv`](docs/publication/stage_11_12/meta_sat_weight_audit.csv); locked **`RolnickLab/DINOvTree`** (`3ca1cae2...`, `211/211` Meta→HF) & **ViT vs. ConvNeXt-Tiny** parity in [`dinovtree_vit_convnext_parity.csv`](docs/publication/stage_11_12/dinovtree_vit_convnext_parity.csv); added isolated Holm–Bonferroni promotion gate [`distillation_layer_up_gate.json`](docs/publication/stage_11_12/distillation_layer_up_gate.json) + [`run_stage11_12_layer_up_gate.py`](scripts/run_stage11_12_layer_up_gate.py) (Davide's custom `"layer up"` code & 2× RTX access marked `pending_gpu_check`); aligned **Plan B (Elsevier EAAI) = `primary`** / **Plan A (IEEE GRSL) = `secondary`** in [`eaai_grsl_artifact_index.csv`](docs/publication/stage_11_11/eaai_grsl_artifact_index.csv); and appended `## 5. Stage 11.12 Closure Status` to [`davide_results_brief.md`](docs/publication/stage_11_11/davide_results_brief.md) (`0` benchmark cell edits). All `10` workbooks verified byte-identically; bibs untouched (`225/237`); frozen winner unchanged. **Stopped awaiting Davide's code/GPU handoff or Stage 11.13 submission initiation.**

Completed **Stage 11.11 — Claim Traceability & Concise 1–2 Page Supervisor Brief** on 2026-12-24 (**no LaTeX, no manuscript prose, zero training/inference, zero protected `TEST` access**). Produced [`claim_traceability_matrix.csv`](docs/publication/stage_11_11/claim_traceability_matrix.csv) (`C01–C16` mapped to exact CSVs, `Stage11_10` workbook sheet names, figure IDs, `p_raw`/`p_exact`/`p_holm`, and `confirmed`/`trade-off`/`downgraded` status), [`eaai_grsl_artifact_index.csv`](docs/publication/stage_11_11/eaai_grsl_artifact_index.csv) (`21` entries: `3T+4F` GRSL, `6T+8F` EAAI), and the `55`-line bullet+table [`davide_results_brief.md`](docs/publication/stage_11_11/davide_results_brief.md) ready for supervisor writing. All `10` prior workbooks (`116-sheet` through `87`-sheet `Stage 11.10` `ea3357df...`) verified byte-identically; bibliographies untouched (`225/237`). **Stopped awaiting explicit direction before Stage 11.12.**

Completed **Stage 11.10 — Final Publication Benchmark and Model Selection Freeze** on 2026-12-24 (CPU-only freeze, `192.89 s`, online W&B [`jf1sryv3`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/jf1sryv3); **zero** new training, inference, protected `TEST` access, or LaTeX manuscript drafting). Consolidated `15` systems (`10` Stage 11 `DinoUNetInspired` models + `3` historical MR-25 thermal baselines + `2` MR-28 multimodal fusion profiles, explicitly flagging `F-P1a` `FP25 = 0.4667` over budget) and audited `16` Holm–Bonferroni-compliant claims (`7` Confirmed Core `C01–C07` · `5` Complementary/Trade-Off `C08–C12` · `4` Explicitly Downgraded/Unsupported `C13–C16`: single-seed `±0.02` IR F1 gaps, real-world pixel-level silhouettes, `Arm 2 > Arm 1 / 16C.7` on `n = 6` AOS scenes after Holm, and generalized POP robustness). Froze **`DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area = 64)`** (`2fede9b9...`) as primary AOS/zero-shot Pareto winner, with `ViT-L SAT-493M`, `ConvNeXt-Tiny Web`, `DINOvTree-B QT`, and `Arm 1 / Arm 2` KD documented as complementary references. Produced concrete page-budgeted blueprints for **Plan A (IEEE GRSL, `≤ 5.0` pp, `3` tables, `4` figs; `$0` GRSS / `$460` non-member)** and **Plan B (Elsevier EAAI, `10–14` pp, `6` tables, `8` figs; recommended for full negative-results narrative)**. Deliverables: [`stage_11_10_model_selection_freeze.md`](docs/publication/stage_11_10_model_selection_freeze.md), `docs/publication/stage_11_10/` (`3` CSVs + JSON), cumulative `87`-sheet `LogXY_Publication_Benchmark_Stage11_10.xlsx` (`ea3357df...`, all `9` prior workbooks preserved byte-identically), and `2` visually verified PNGs. **Stopped awaiting explicit approval for Stage 11.11 — IEEE GRSL and Elsevier EAAI Publication Preparation.**

Completed **Stage 11.9 — Independent Validation and Statistical Ablation** on 2026-12-24 (Apple M4 MPS FP32 at `256×320`, `4,742.6 s`, online W&B [`qn84fsjt`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/qn84fsjt); `8` new multi-seed checkpoints; zero protected `TEST` access; `AIResQ_Benchmark.zip` not reopened). **Key verified findings (`B = 5,000` paired bootstrap, exact sign-flip for `n ≤ 12`, Holm–Bonferroni across `7` families = `71` tests):** (1) **Multiplicity attenuation:** `34` raw `p < 0.05` → **`26` Holm-significant**; on `n = 6` AOS scenes (`O1–O6`, exact min two-sided sign-flip `p = 0.03125`), **only `Pseudo − Box` (`+0.5752 R25, p_exact = 0.03125, p_holm = 0.0032`)** survives Holm, while `ViT-L SAT − ViT-S` (`−0.0727, p_holm = 0.224`) and `Arm 2 − Arm 0` (`−0.0752, p_holm = 0.224`) attenuate to NS; on `IR val600`, `ViT-L SAT − Web` (`+0.0433 R50, p_holm = 0.0096`) holds and `DINOvTree − ViT-B` is completely null (`ΔR50 = 0.000, p_holm = 1.000`). (2) **3-seed stability (`20261210–20261212`):** `AOS a64` is rock-solid (`Arm 0: 0.9705 ± 0.0080, CV = 0.82%`), whereas `IR F1@50` fluctuates strongly (`Arm 0: ±0.0443`, `ConvNeXt-T: ±0.0895`); `Arm 1/2` drop vs. `Arm 0` on `IR R50` (`−0.0233/−0.0333, p_holm = 0.015/0.010`) and `POP ZS R50` (`−0.0725/−0.0679, p_holm = 0.0032`). (3) **`cal100` HPO instability (`B_cal = 200`):** `P(min_area < 64)` = **`68%` (`ConvNeXt-T`), `66%` (`ViT-L SAT`), `60%` (`Box`), `59%` (`Arm 0`, `H = 2.20 b`)**, confirming the Stage 11.6 calibration confound. (4) **Non-TEST `POP dev200` (`F13/F14 → F15/F16`, `542` GT):** severe flight-driven shift (`ZS R50 = 0.12–0.23, FP50 = 0.645–2.940`, dominated by `F16`; `Box` beat `Pseudo` by `+0.0650, p_holm = 0.0032`; `9/10` models violate `0.425 FP/img` even after `POP cal200` recalibration). Deliverables: [`stage_11_9_validation_ablation_report.md`](docs/publication/stage_11_9_validation_ablation_report.md), `docs/publication/stage_11_9/` (`12` CSVs + JSON), cumulative `81`-sheet `LogXY_Publication_Benchmark_Stage11_9.xlsx` (`26872f5c...`, all `8` prior workbooks preserved byte-identically), portable CUDA 5-seed template, and `7` visually verified PNGs. **Stopped awaiting explicit approval for Stage 11.10 — Final Publication Benchmark and Model Selection.**

Completed **Stage 11.8 — Boundary Detection and Occlusion Analysis** on 2026-12-24 (zero retraining, `9` preserved checkpoints, `1,707.52 s` on M4 MPS FP32, online W&B [`v19jh4x2`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/v19jh4x2); **zero Otsu GT used**; zero Stage 11.9 / protected `TEST` access). Separated **Tier 1** (local mask audit: `0` real human pixel masks across `IR val600`/`RGB val`/`AOS`; `ISIC2016` excluded), **Tier 2** (`36` synthetic `MR-29` scenes × `16` views = `576` frames, exact amodal & visible human silhouettes), and **Tier 3A/3B** (real `IR val600` & `AOS Zenodo 4024677` box/component proxy diagnostics). **Key verified findings (`B=2,000` paired bootstrap):** (1) **Boundary hypothesis confirmed (`Tier 2`):** `ViT-S Pseudo` vs `Box-Mask` **`visBIoU 0.1566 vs 0.0040 (+0.1526, p=0.000)`**, `MaskIoU 0.4220 vs 0.1576 (p=0.000)`, `BF1 0.5051 vs 0.0397`, `HD95 6.39 vs 16.21 px`, `box_fill 0.609 vs 0.817`; real IR `a64 AP75 0.7938 vs 0.1059` (`FP50 −0.2333, p=0.000`); real AOS `MR-25 a64 R25 0.9844 vs 0.3698 (+61.46 pp, scene p=0.000)`. (2) **Supervision & KD beat backbone choice:** `Arm 1 (0.2033, p=0.000)` & `Arm 2 (0.1933, p=0.000)` led `visBIoU` over `Arm 0 (0.1621)`; non-distilled backbone deltas were NS (`p=0.240–0.481`). (3) **Root cause of KD's IR drop (`Tier 3A`):** KD cut warm-glare FPs (`125→76/66`) **while fragmenting real IR bodies (`Frag GT: 8→11→17→26`, `Loc Err: 30→39→53→61`)**; `DINOvTree-B` was cleanest (`5` frag, `FP50=0.1833, F1=0.8889`). (4) **Occlusion & clutter (`Tier 2`/`3B`):** `84–95%` of MV misses sit in oracle blind spots; hot `310 K` bg collapses all thermal models (`single R25=0.000`); **`97–100%`** of empty AOS clutter (`F8/F10`) is warm sunlit hotspots (`6.7–10.9` vs `Box` `6.2` cool canopy); `a64` beat `a48` on non-distilled `FP25` (`ViT-S 0.533→0.333, FROC25 0.880→0.995`). Deliverables: [`stage_11_8_boundary_occlusion_report.md`](docs/publication/stage_11_8_boundary_occlusion_report.md), `docs/publication/stage_11_8/` (`11` CSVs + JSON), cumulative `71`-sheet `LogXY_Publication_Benchmark_Stage11_8.xlsx` (`f76dd23a...`, all `7` prior workbooks preserved byte-identically), and `8` local PNGs. **Stopped awaiting explicit approval for Stage 11.9 — Independent Validation and Statistical Ablation.**

Completed **Stage 11.7 — Contrastive Distillation Loss (Thermal Teacher → AOS Student)** on 2026-12-23 (independent execution on M4 MPS FP32 at `256×320`, `7,353.65 s`, `15` new models trained + `13` Stage 11.6 controls reused SHA-256 verified, `s116_ir_parity_max_diff=0.00000`, online W&B [`7k5jra02`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/7k5jra02), zero step-reset warnings; zero Stage 11.8 boundary GT, zero protected `TEST` access). Implemented collision-guarded spatial/patch-level InfoNCE (`contrastive_distillation.py`, salience-balanced CPU anchors `p_T≥0.15`, `τ=0.10, fn_cos=0.85, r=1, λ_ctr=0.10`) across **Arm 2** (pure contrastive, `6` LOSO folds), **Arm 2b** (feature+contrastive, `6` folds), and `3` exploratory `O6` ablations (`τ∈{0.07,0.20}`, `no_guard`). **Key verified findings (`B=2,000` paired bootstrap):** (1) **AOS `strict_oof_loso`:** `Arm 2` led all `3` families (**`MR-25 FROC25=0.9792, R25=0.9792, AP50=0.2571 [2.36× Arm 1], FP25=0.4667, emp=0.0500`**; **`Single_A R25=0.7760, AP50=0.2804`**; **`C2_N96 R25=0.8438, FP25=0.3000`**; NS vs `Arm 1` on `MR-25 R25`: `+1.56 pp, p=0.224/0.457`), while `Arm 2b` interfered negatively (`MR-25 R25=0.9427, p=0.003` vp vs `Arm 2`); (2) **Confound-isolation discovery (`matched_a64_oof_loso`):** under fixed `area=64, p90, thr=0.99`, **`Arm 0` jumped from `0.6875/0.8750/0.6000` to `0.9844/0.9792/0.2667/0.0000`**, proving `cal_hpo_0.425` (`min_area=24`) drove most of `Arm 0`'s Stage 11.6 `strict_oof_loso` lag; under matched `a64`, `Arm 2` trailed on `MR-25 R25` (`0.9219`) **but kept highest AOS `AP50` across all `3` families (`0.2583` vs `0.1236` `Arm 1`)**; (3) **Negative on IR `val600` (`a64`):** `Arm 2/2b` lowered `AP` (`0.6580→0.5547/0.5661`), `AP75` (`0.7797→0.6523/0.6753`), and `R50` (`0.9467→0.9133/0.9167, p=0.000`); (4) **FN guard (`fold O6`):** removing guard dropped `F8 cos 0.576→0.451`, `MR-25 a64 R25 0.864→0.818`, and raised empty clutter `6.7→8.2` (`τ=0.07` hit `5.5` clutter / `0.9545 O6 R25`). Deliverables: [`stage_11_7_contrastive_distillation_report.md`](docs/publication/stage_11_7_contrastive_distillation_report.md), `docs/publication/stage_11_7/` (`11` CSVs + JSON), cumulative `60`-sheet `LogXY_Publication_Benchmark_Stage11_7.xlsx` (`8616a8e1...`, all `6` prior workbooks preserved byte-identically), and `8` local PNGs. **Stopped awaiting explicit approval for Stage 11.8 — Boundary Detection and Occlusion Analysis.**

Completed **Stage 11.6 — Cross-Representation Teacher–Student Self-Distillation (Thermal Teacher → AOS Student)** on 2026-12-23 (independent execution on M4 MPS FP32 at `256×320`, `3,652.23 s`, `13` models, exact FP32 cached grids `eq_max_abs_diff=0.0`, online W&B [`b1sihjtp`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/b1sihjtp); zero contrastive KD, zero protected `TEST` access). Frozen `ViT-S/16 Web` + preserved `16C.7` teacher (`2fede9b9...`, `24,520,825` frozen) distilled into fresh `DinoUNetInspired` students (`2,924,281` trainable, `seed=20261210`, `10` ep, `AdamW 3e-4`) using strictly **non-contrastive cross-representation** `R0_single_view → 10 MR-18C AOS modes` (`0.0 px` alignment error) under **zero-leakage 6-fold scene-disjoint LOSO (`O1..O6`, `250` unlabeled pairs/fold, `F8/F10` & `TEST` excluded)**. **Key verified findings (`B=2,000` paired bootstrap):** (1) **OOF Feature Alignment (`P_glv_N32_R35_mm`):** `F4/F8/F16/F32` cosine surged from `0.7119/0.7291/0.5703/0.6218` (`Arm 0`) to **`0.8905/0.9728/0.7876/0.9161` (`Arm 1`)** and **`0.8928/0.9729/0.7875/0.9187` (`Arm 1b`)**; (2) **Strict OOF Real AOS (`pos30` vps + unseen `F8/F10`):** Canonical **`MR-25`** `OOF R25` jumped **`0.8750 → 0.9635 (+8.85 pp; vp p=0.001, scene p=0.030)`** (`Arm 1`, `FROC25 0.6875→0.9427`, `empty_FP 0.1333→0.0667`) and **`0.9740 (+9.90 pp; vp p=0.000, scene p=0.002)`** (`Arm 1b`, `AP25=0.9731`, `FROC25=0.9115`, `empty_FP=0.0333`); **`C2_N96`** surged **`0.6094 → 0.7812/0.7865 (+17.19/+17.71 pp, p=0.000)`**; **`Single_A`** rose `0.4115 → 0.5938/0.5573`; raw empty clutter (`thr=0.30, a≥64`) dropped **`F8: 9.2→7.2→5.8`**, **`F10: 10.2→7.0→5.4`** comps/img; (3) **Honest caveats:** both KD arms traded **`−2.0/−2.3 pp` IR `val600` `a64` `R50` (`0.9467→0.9233/0.9267, p=0.000`)** & AP (`0.6580→0.5962/0.6057`) for **`FP50` suppression (`0.3383→0.2633/0.2367, p=0.000`, `F1_50 0.8286→0.8567`)**; fresh `Arm 0` underperformed preserved `16C.7` (`0.9948/0.9750/0.3333/0.0000`), so KD closed the gap vs. matched `Arm 0` rather than surpassing `16C.7`; `Arm 1b` vs `Arm 1` was NS on AOS (`p=0.616/0.761`); `LOSO FP25` (`0.5333/0.5667`) stayed above `0.425`. Deliverables: [`stage_11_6_self_distillation_report.md`](docs/publication/stage_11_6_self_distillation_report.md), `docs/publication/stage_11_6/` (`10` CSVs + JSON), cumulative `49`-sheet `LogXY_Publication_Benchmark_Stage11_6.xlsx` (`e161d9c8...`, all `5` prior workbooks preserved byte-identically), and `7` local PNGs. **Stopped awaiting explicit approval for Stage 11.7 — Contrastive Distillation Loss.**

Completed **Stage 11.5 — DINOv3 ViT-S/16 Web vs. ConvNeXt-Tiny Web for Thermal Person Detection and AOS** on 2026-12-23 (independent execution on M4 MPS FP32 at `256×320` via exact cached hierarchical stages, `eq_max_abs_diff=0.00e+00`, online W&B [`8u1kvsar`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/8u1kvsar) + 10-ep training run [`wq570x0g`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/wq570x0g); zero protected `TEST` access). Implemented `DinoUNetConvNeXtInspired` (`convnext_dino_unet.py`) wrapping `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` (`bd30a945...`, `27.82M` frozen, `2,911,993` trainable [`−12,288` vs `ViT-S`]) against preserved `ViT-S/16 Web` (`4610ad75...`, ckpt `2fede9b9...`, `2,924,281` trainable). **Key verified findings (`B=2,000` paired bootstrap):** (1) **Speed:** ConvNeXt-Tiny trained `10` ep in **`122.8 s`** vs `172.7 s` (`1.41×` faster, `cal_dice=0.8716`) and inferred `1,754` AOS frames in **`34.8 s` (`19.83` vs `33.64 ms/img`, `1.70×` faster)**; (2) **IR `val600` (matched `a64`):** ConvNeXt-Tiny hit new-best **`AP75=0.8265` (`+3.27 pp` vs ViT-S `0.7938`)**, `AP=0.6808`, `FP50=0.2800` (`p=0.333`), `ctr_err50=1.52 px`, while `ViT-S` led `R50` (`0.9550` vs `0.9400`, `p=0.041`), `AP25` (`0.9764`), `AP50` (`0.9237`), and `Q1`/`R20` (`0.9933/0.9718` vs `0.9867/0.9671`); (3) **Real AOS `MR-25` (`40` non-TEST vps):** ConvNeXt-Tiny ranked **#2 overall** (**`FROC25=0.9896`, `AP25=0.9711`, `LOSO R25=0.9550`**, `FP25=0.3667` at `a64` / `0.5000` at `a48`, `emp=0.0833/0.0500`), **but** AOS `AP50` fell to **`0.0955` (`0.1141` at `a64`)** vs `ViT-S` `0.3143` (and `Single_A` `0.6884` vs `0.8352`); (4) **Features:** ConvNeXt led native-stage AUROC everywhere (AOS `S4: 0.9710 vs 0.9393`), with low cross-arch CKA (`0.56→0.19/0.24→0.31/0.38`) showing strong complementarity. Deliverables: [`stage_11_5_vit_vs_convnext_report.md`](docs/publication/stage_11_5_vit_vs_convnext_report.md), `docs/publication/stage_11_5/` (`14` CSVs + JSON), cumulative `39`-sheet `LogXY_Publication_Benchmark_Stage11_5.xlsx` (`2bc6cadc...`, all `4` prior workbooks preserved byte-identically), and `8` local PNGs. **Stopped awaiting explicit approval for Stage 11.6 — Cross-Modal Teacher–Student Self-Distillation.**

Completed **Stage 11.4 — DINOvTree Architecture, Forest Representation Learning and Transfer Learning Investigation** on 2026-12-23 (independent execution on M4 MPS FP32 at `256×320` via exact memmap-cached frozen semantic grids, `eq=0.00e+00`, online W&B [`mxhetvsq`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/mxhetvsq) + initial 8-arm training run [`nk3ht4ex`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/nk3ht4ex); zero protected `TEST` access). Audited `RolnickLab/DINOvTree` (`arXiv:2603.23669`, ECCV 2026): confirmed **`freeze_backbone = False`** (full `ViT-B/16` fine-tuning, `1.66%–2.96%` QKV L2 drift across blocks 1–12; AOS linear CKA `0.9009 → 0.6774`), lossless `211`-tensor `Meta → HF` mapping (`0` missing, `max|k_bias|=0.0`, `mask_token` `[1,768]→[1,1,768]`), and excluded `14.2M` tree-species/height head params (native attention probes reveal a rigid tree-crown center prior). Executed controlled 4-arm `ViT-B/16` transfer (`Web` vs `dinovtreeb_quebectrees.pth` `3ca1cae2...`, × `Base` vs `SpatialQuery K=8, heads=4`, plus `GlobalQueryCollapse` diagnostic): (1) **ForestPersons RGB `protocol_v8` (`eval200`):** `C: DINOvTree-B QT + Dino U-Net` **cut `FP50/img` by `−0.1200` (`0.345 → 0.225`, 95% CI `[−0.195, −0.050]`, `p = 0.000`)** and raised `AP50` `0.4710 → 0.6369` (`+16.59 pp`), `AP` `0.1573 → 0.2679`, `FROC25` `0.7991 → 0.8356` (`ΔR50=+0.0137, p=0.639`); (2) **ForestPersonsIR `val600`:** identical `R50=0.9467`, modest ranked gains for `C` (`AP 0.6520→0.6680`, `AP75 0.7769→0.7860`, `R25 0.9800→0.9900`); **global-collapse diagnostic hurt ranked `AP50` `−4.15 pp` (`0.9122→0.8707`) and `AP75` `−3.89 pp`**; (3) **Real AOS `MR-25` (`40` non-TEST vps):** `DINOvTree-B QT` beat `ViT-B Web` on pooled ranked metrics (`FROC25 0.9531→0.9635`, `AP50 0.1062→0.1572`), **but** overshot LOSO FP budget (`FP25 0.4333→0.5000/0.5333`) and nearly doubled `empty_FP` (`0.1333→0.2167`, `ΔR25=0.0, p=1.0`); `ViT-S Web (16C.7)` (`0.9948/0.9750/0.3333/0.0000`) and `ViT-L SAT-493M (11.2)` remain top AOS/IR references. Deliverables: [`stage_11_4_dinovtree_investigation_report.md`](docs/publication/stage_11_4_dinovtree_investigation_report.md), `docs/publication/stage_11_4/` (`13` CSVs + JSON), cumulative `29`-sheet `LogXY_Publication_Benchmark_Stage11_4.xlsx` (`a23421c9...`, preserving `Stage11_3`/`Stage11_2`/`116`-sheet workbooks unchanged), `5` local PNGs. **Stopped awaiting explicit approval for Stage 11.5 — ViT vs. ConvNeXt-Tiny.**

Completed **Stage 11.3 — Matched DINOv3 ViT-S Web vs. ViT-L Web vs. ViT-L SAT-493M Comparison with Dino U-Net** on 2026-12-23 (independent execution on M4 MPS FP32 at `256×320` via exact memmap-cached frozen semantic grids, `max_abs_diff=0.00e+00`, online W&B [`itpeu0s5`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/itpeu0s5) + training curve [`29pud66o`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/29pud66o); preserved ViT-S & Stage 11.2 SAT-493M checkpoints reused without retraining; zero protected `TEST` access). Trained `facebook/dinov3-vitl16-pretrain-lvd1689m` (`SHA-256: dcb2e451...`, ImageNet norm, `3,251,961` trainable params matching SAT-493M, `385.3s`, `loss: 1.0442→0.1965`, `cal_dice: 0.8671`, ckpt `SHA-256: 306ebcc7...`). **Key factorial findings (`B=2,000` paired bootstrap):** (1) **Q1 Capacity (`ViT-L Web − ViT-S Web`) HURTS both domains:** IR `val600` (`area=64`) `AP 0.6673→0.6394`, `AP75 0.7938→0.7776`, `R50 0.9550→0.9300` (`-2.50 pp, p=0.001`); AOS MR-25 `FROC25 0.9948→0.9427`, **`AP50` collapsed `0.3143→0.0568` (`-25.75 pp`)**, `LOSO R25 0.9750→0.9297`, `LOSO FP25 0.3333→0.6333`; (2) **Q2 Satellite Pretraining (`ViT-L SAT − ViT-L Web`, identical ViT-L capacity) RESCUES ViT-L:** IR `val600` (`area=64`) **`AP 0.6827 (+4.33 pp)`, `AP75 0.8195 (+4.19 pp)`, `R50 0.9733 (+4.33 pp, p<0.001)`, `FP50 0.2900` (even below ViT-S `0.3067`!)**; AOS MR-25 `FROC25 0.9688`, **`AP50 0.3223 (5.67×)`**, `LOSO FP25 0.4667` (`0.3000` at `area=64`); (3) **Pareto zero-shot AOS winner remains `ViT-S Web (16C.7)`** (`FROC25 0.9948`, `LOSO R25 0.9750`, `FP25 0.3333`, `4.6×` faster; matched `area=64` scene-cluster `SAT−ViT-S ΔR25=-0.0625, p=0.035`); (4) **Feature analysis:** raw frozen `ViT-L Web` has highest Stage-4 centroid AUROC (`0.979/0.950`) yet extreme Stage 3→4 rotation (`0.123 AOS` vs SAT `0.856`, `CKA=0.424`) and weakest AOS GT-box probability activation (`Q1 mean 0.267 vs 0.354`), causing shrunk core boxes. Deliverables: [`stage_11_3_vitl_web_comparison_report.md`](docs/publication/stage_11_3_vitl_web_comparison_report.md), `docs/publication/stage_11_3/` (`13` CSVs + JSON), cumulative `20`-sheet `LogXY_Publication_Benchmark_Stage11_3.xlsx` (preserving `Stage11_2.xlsx` & `116`-sheet `0d78e120...`), and `7` local PNGs. **Stopped awaiting explicit approval for Stage 11.4 — DINOvTree.**

Completed **Stage 11.2 — DINOv3 ViT-L/16 SAT-493M + Dino U-Net for Thermal and AOS Person Detection** on 2026-12-23 (independent execution on M4 MPS FP32 at `256×320`, online W&B [`2gws6vns`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2gws6vns) + 10-ep training run [`wml6yio0`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/wml6yio0); zero protected `TEST` access; Stage 11.3 config prepared only, not executed). Updated Stage 11 roadmap ownership to reflect full independent execution (supervisor code/GPU optional, non-blocking). Verified `facebook/dinov3-vitl16-pretrain-sat493m` (`SHA-256: 4e6356d9...`, SAT norm `[0.43,0.411,0.296]/[0.213,0.156,0.143]`, blocks `(6,12,18,24)`, `325 = 1+4+320` tokens, `3,251,961` trainable params [`+327,680` vs ViT-S], `online/cached diff=0.00e+00`, peak `2,249 MiB`, `702.6s` training; ckpt `SHA-256: c64d1454...`). **Key verified findings (scale-confounded vs. ViT-S Web until Stage 11.3):** (1) **In-domain ForestPersonsIR `val600`** (`cal100`-locked `mask=0.30, area=48, p90, thr=0.99`): **`AP=0.6793`, `AP25=0.9488`, `AP50=0.9265`, `AP75=0.8157` (`+2.19 pp` vs ViT-S `0.7938`), `R50=0.9733` (`+1.83 pp`, `+11` people, `R20=1.0000`), `FP50=0.3950`** (`≤0.425`), `108.6 ms/img` (`4.6×` slower than ViT-S); (2) **Zero-shot Real AOS `Zenodo 4024677` (`40` non-TEST vps, `192` GT, canonical MR-25 `N16, R5.5`):** **`FROC25@0.425=0.9688` (`-2.60 pp` vs ViT-S `0.9948`), `AP25=0.9603`, `AP50=0.3223`, `LOSO R25=0.9250` (`-5.00 pp` vs ViT-S `0.9750`), `LOSO FP25=0.4667` (over `0.425`), `empty_FP=0.0000`**; matched `min_area=64` diagnostic brought `LOSO FP25` to **`0.3000`** (`DetFusion_DG: 0.2667`, `empty_FP=0.0000`) at `LOSO R25=0.9023`. Deliverables: [`stage_11_2_vitl_sat493m_dino_unet_report.md`](docs/publication/stage_11_2_vitl_sat493m_dino_unet_report.md), `docs/publication/stage_11_2/`, separate `9`-sheet `LogXY_Publication_Benchmark_Stage11_2.xlsx` (preserving `116`-sheet internship workbook `0d78e120...` unchanged), `6` local PNG charts, and cached `548.5 MiB` AOS FP32 prob maps for Stage 11.8. **Stopped awaiting explicit approval for Stage 11.3 (`ViT-L/16 Web` control).**

Completed **Stage 11.1 — Publication Research Roadmap and Scientific Novelty Audit** on 2026-12-23 following the supervisor meeting with Dr. Davide Baroli (separate post-internship publication track; completed internship handover `Stages 1–10.12` @ `8cb3bec` and frozen `225`-entry `docs/literature/references.bib` remain untouched). Created [`docs/publication/PUBLICATION_RESEARCH_ROADMAP.md`](docs/publication/PUBLICATION_RESEARCH_ROADMAP.md) (`Stages 11.1–11.13`, cleanly separating principal supervisor asks `11.2`/`11.6–11.7`, additional investigations `11.4`/`11.5`, and scientific controls `11.3`/`11.8–11.13`), extended canonical publication bibliography (`docs/publication/references.bib`: `237` entries = `225` preserved + `12` newly verified), `7` structured CSV matrices (`publication_research_roadmap.csv`, `supervisor_recommendations.csv`, `literature_search_log.csv`, `publication_novelty_matrix.csv`, `closest_publication_comparison.csv` [`17` papers], `publication_experiment_plan.csv`, `publication_references_delta.csv`), [`journal_comparison.md`](docs/publication/journal_comparison.md) (Plan A: **IEEE GRSL** ≤5 pp vs. Plan B: **Elsevier EAAI**), [`DAVIDE_SCIENTIFIC_BRIEF.md`](docs/publication/DAVIDE_SCIENTIFIC_BRIEF.md), and the local 4-page PDF report (`LogXY_Stage_11_1_Publication_Roadmap_and_Novelty_Audit.pdf` outside Git). Zero training, inference, protected `TEST` evaluation, large downloads, or manuscript writing executed. **Stopped awaiting explicit approval before Stage 11.2.**

Packaged **Stage 10.12 Final Project Delivery** on 2026-12-17 as a verified local bundle (`LogXY_Final_Handover_2026-12-17/` and `LogXY_Final_Handover_2026-12-17.zip` outside Git, status **`packaged_held_not_delivered`**). Consolidates all `4` PDF reports (`118 pp`, `102 pp`, `25 pp`, `7 pp`), the `18`-slide vector PDF & editable PPTX deck (`0` speaker notes per researcher instruction), all `4` editable LaTeX source archives, the **116-sheet workbook** (`SHA-256: 0d78e120...`, unchanged) + `11` PNG charts + MR-13/Stage-9 CSV/JSON exports, the `225`-entry BibTeX bibliography & Stage 10.7 review tables, Stage 10.10 W&B audit & Stage 10.11 `logxy-cluster` skill + `30` config profiles, and the `48` reviewed showcase exhibits with a complete SHA-256 manifest ([delivery record](reports/delivery/README.md)). **No external delivery, PoliTO submission, or GitHub release has been performed**; held locally awaiting explicit researcher dispatch instruction.

Completed **Stage 10.11 Claude Code Skill and Research Continuation** on 2026-12-17. Updated [SKILL.md](.claude/skills/logxy-cluster/SKILL.md) and [architecture-selection.md](.claude/skills/logxy-cluster/references/architecture-selection.md) with Stage 9 selected pipelines (`30` profiles, `20` routing rules), Phase 16C.7 / MR-25 / MR-28 `thermal_dino_unet_pseudo_mask` calibration & AOS leadership (`test1376` untouched), retired/rejected guardrails, and new [`/logxy-cluster inspect-selection` / `verify-handover`] commands; added [research-continuation.md](.claude/skills/logxy-cluster/references/research-continuation.md) documenting research history, known scientific/operational limitations, and pre-field engineering priorities.

Completed [Stage 10.10 Final W&B and Benchmark Delivery](reports/wandb_delivery/README.md) on 2026-12-17 via read-only live API and workbook inspection. Reconciled all `367` live runs in `canberkandemir23-politecnico-di-torino/logxy` (`346` finished, `14` failed, `4` killed, `3` crashed) against MR-13 (`365` prior + `za4goo6z` + `iyz4y6n0`), preserved `34` failed/crashed/killed/interrupted provenance rows ([wandb_failed_interrupted_provenance.csv](reports/wandb_delivery/wandb_failed_interrupted_provenance.csv)), verified all `116` sheets of `LogXY_Benchmark_20261213_selection.xlsx` (`0` cached formula errors, unchanged `0d78e120...`) + `11` PNG/`11` SVG companion charts, and consolidated `49` unresolved historical discrepancies/gaps/literature leads ([unresolved_historical_evidence.csv](reports/wandb_delivery/unresolved_historical_evidence.csv)).

Completed **Stage 10.9 Final GitHub Repository Cleanup** on 2026-12-17. Updated [README.md](README.md), [docs/REPOSITORY_MAP.md](docs/REPOSITORY_MAP.md), [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md) (aligning `thermal_dino_unet_pseudo_mask` with Phase 16C.7 calibration and MR-25/MR-28 AOS selection while preserving Phase 16C.6 provenance), [docs/CLEANUP_CANDIDATES.md](docs/CLEANUP_CANDIDATES.md), and [docs/GITHUB_RELEASE_CHECKLIST.md](docs/GITHUB_RELEASE_CHECKLIST.md). Added `/presentation_output/` to `.gitignore`, removed `21` gitignored regenerable local `.chart-data-*` temporary directories (`0` tracked files removed), verified `0` ignored-but-tracked files, `0` tracked binary deliverables, and `0` broken relative Markdown links, and expanded `.github/workflows/ci.yml` with `tests/test_scientific_review.py` (including `test_repository_cleanup_hygiene`). All historical scripts, configs, reports, Stage `10.4`–`10.8` local deliverables, and the **116-sheet workbook** remain unchanged. Stage 10.10 awaits explicit researcher approval.

Completed [Stage 10.8 Final Research Presentation](reports/presentation/README.md) on 2026-12-17 for Dr. Davide Baroli (omitting speaker notes per researcher instruction). Produced the private `18`-slide `16:9` vector LaTeX PDF (`LogXY_Final_Research_Presentation.pdf`), the matching `18`-slide editable PowerPoint (`LogXY_Final_Research_Presentation.pptx` embedding `21` visual assets including `3` animated showcase GIFs with zero speaker note text) and the `42`-entry `Editable_LaTeX.zip` archive. Clean independent double-Tectonic `0.17.0` rebuild matched `18/18` slides identically in extracted text and 72 dpi pixels with zero LaTeX warnings (`17` `exhibits.csv` SHA-256 digests verified). All prior reports and the **116-sheet workbook** remain unchanged. The binaries and LaTeX source archive remain local outside Git. Stage 10.9 awaits explicit researcher approval.

Completed [Stage 10.7 Scientific and Technical Report Review](reports/review/README.md) on 2026-12-17. Verified [29 cross-document metric checks](reports/review/cross_document_checks.csv) directly against archived CSV/JSON sources (`SHA-256` verified), confirmed independent clean Tectonic `0.17.0` archive rebuilds across all three reports (`118/118`, `25/25`, `7/7` exact pages and 72 dpi pixels, zero LaTeX warnings), audited `58` equations (`48` + `10`), `15` algorithms, `77` figures (`59+13+5`), `49` tables (`39+8+2`), `891` PDF links and `225` canonical bibliography entries (`11` open leads tracked), standardized remaining UK/US spellings in the private `10.6` executive summary, and confirmed zero broken relative Markdown links. The 102-page and 118-page technical reports, the 25-page university report and the **116-sheet workbook** remain unchanged. Stage 10.8 awaits explicit researcher approval.

Completed [Stage 10.6 Final Executive Research Summary](reports/executive/README.md) on 2026-12-17. The private 7-page A4 executive summary synthesizes the revised 118-page technical report, the 25-page university report, the final model selection archive and the 116-sheet cumulative workbook across five numbered sections, five figures, two tables, 13 IEEE-style hyperlinked references and 37 PDF links (`14` unique external DOIs/URLs). All 49 report-ready evidence rows matched archived CSV/JSON sources (`36` provenance entries) with distinct evaluation protocols preserved, and the independent 27-entry `Editable_LaTeX.zip` rebuild under Tectonic `0.17.0` reproduced all 7 pages identically in extracted text and 72 dpi pixels with zero LaTeX warnings. The 116-sheet workbook, the two technical report editions and the university report remain unchanged. The PDF and editable archive remain local outside Git, and no new training, inference, protected TEST evaluation, hardware testing or W&B runs were started. Stage 10.7 awaits explicit researcher approval.

Completed [Stage 10.5 Official PoliTO Internship Report](reports/internship/README.md) on 2026-12-15. The private 25-page assessment copy uses the revised 118-page source. The independent archive build reproduced every rendered page. All 102 numerical benchmark and profile cells were checked. No submission, approval or completed-hours claim. The 116-sheet workbook and showcase remain unchanged. Stage 10.6 awaits researcher review and explicit initiation.

Revised [Stage 10.4](reports/technical/README.md) on 2026-12-14. The original 102-page internal edition remains preserved. The 118-page revision has 59 figures, 39 tables and 113 cited sources. The clean editable archive reproduced all 118 pages. The conversion pilot now reports AP50 and recall separately. Regression passed 855 tests with three skips and three warnings. The public showcase and 116-sheet workbook are unchanged. Stage 10.5 awaits researcher review and explicit initiation.

Completed [Stage 10.4 Final Technical Research Report](reports/technical/README.md) on 2026-12-14 for internal review. The 102-page report covers 218 registry records and 98 negative or inconclusive records. The editable archive rebuilt with identical rendered pages after two Tectonic invocations. Checks verified 49 primary evidence rows, 116 workbook sheets and 53 local figure digests. Local regression passed 854 tests with 3 skips and 3 warnings under the pinned NumPy version. The PDF, manuscript and local imagery remain outside Git. No experiments or W&B runs were started. Wait for researcher review and explicit initiation of Stage 10.5 Official PoliTO Internship Report.

Completed [Stage 10.3 Professional GitHub README & Visual Research Showcase](docs/showcase/README.md) on 2026-12-14. The [README](README.md) links 14 supporting pages, 30 profiles, 20 routes and 11 external checkpoint records. The [manifest](docs/showcase/asset_manifest.csv) accounts for 48 public files including six GIFs and a 72-second video. Restricted ETRI image derivatives remain local. The [validation record](docs/showcase/validation.md) covers the live page and thermal recall audit. Full regression passed 852 tests with 3 skips and 3 warnings. No training, detector inference, protected TEST evaluation, W&B runs or workbook changes. The internal technical report followed in Stage 10.4.

Completed [Stage 10.2 Research History & Evidence Mapping](docs/report_preparation/research_history_evidence_mapping_report.md) on 2026-12-14. The frozen history covers 218 registry entries, 7,133 source records, 349 literature links and 49 selected rows across 24 comparisons. [Blueprint](docs/report_preparation/technical_report_blueprint.md) and [gaps](docs/report_preparation/missing_evidence_register.csv) are ready for review. The workbook is unchanged. Local regression passed 845 tests with 3 skips and 3 warnings. No report drafting. The showcase followed as Stage 10.3.

Completed [Stage 10.1 Literature & Bibliography Audit](docs/literature/bibliography_audit_report.md) on 2026-12-14. The [shared bibliography](docs/literature/references.bib) resolves 225 citations. [Eleven open cases](docs/literature/missing_unverified_references.csv) include unavailable correspondence. Local tests passed 837 with 3 skips and 3 warnings. The 116-sheet workbook is unchanged. Wait for researcher review and explicit initiation of Stage 10.2.

Completed [Final Model & Pipeline Selection](docs/reports/final_model_pipeline_selection_2026-12-13.md), stage 9 of 10. The [selection archive](docs/benchmarks/final_selection_20261213/) covers 18 original candidates, 30 profiles, 20 routes and 11 verified checkpoint hashes. Static thermal consensus with RGB rescue is the recall reference. Per-view localization refinement exceeds the FP budget. Synchronized motion results remain synthetic. [Aggregate W&B run iyz4y6n0](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/iyz4y6n0) finished online. The 116-sheet workbook preserves all 110 source sheets. Tests passed 832 with 3 skips and 3 warnings. [Handover](docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md#handover-sequence) is paused pending researcher review and explicit initiation of 10.1 Complete Literature & Bibliography Audit.

Completed [MR-13 Final Benchmark Consolidation](docs/reports/mr13_final_benchmark_consolidation_2026-12-13.md) on 2026-12-13. Stage 8 of 10. The [evidence archive](docs/benchmarks/mr13_consolidation_20261213/) covers 215 registry entries, 7,133 source records, 365 prior W&B runs and 720 workbook checks. The new 110-sheet workbook preserves all 81 historical sheets. [Online retrospective](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/za4goo6z). 826 passed and 3 skipped. No new inference or protected evaluations. Final Model & Pipeline Selection remains pending.

Completed [MR-27B AOS camera compatibility, geometric robustness and multimodal integration](docs/reports/mr27b_camera_compatibility_2026-12-13.md) on 2026-12-13. The documented L-BLAST color stream can feed RGB models after decoding. Thermal fusion needs a separate registered sensor. On five O6 validation viewpoints, thermal consensus reached 22/22 at 1.0 FP/image, exceeding the 0.425 calibration budget. A −10% depth bias reduced hits to zero. RGB localization before consensus raised AP50 from 0.2510 to 0.7570 at nominal geometry. Software perturbations used fixed TRAIN and independent simulation calibration. [W&B 05035byl](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/05035byl) finished online. The 13 CSVs, JSON, architecture, 11 local figures and 81-sheet workbook preserve prior results. Tests passed 817 with three skips. Stopped before final benchmark consolidation.

Completed **MR-30 AOS Drone Swarm Simulation** on 2026-12-13. Moving thermal MV at 1.2 m/s across six paired scenes improved from 3/18 to 13/18 detections at locked IoU25. FP/image changed from 3.500 to 0.000 and FROC25 at 0.425 from 0.056 to 0.778. This synthetic study used 123 acquisition units, 1,968 paired viewpoints and 640 tracking observations. The [technical report](docs/reports/mr30_aos_drone_swarm_simulation_2026-12-13.md) covers protocol limits, 16 CSVs, the summary JSON, 10 local figures, and the 77-sheet workbook `LogXY_Benchmark_20261213_mr30.xlsx`. [Online W&B run zqkt5yzp](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/zqkt5yzp) used the preserved primary prediction caches from `jjwsydnc`, which exited during export. The regression suite passed 806 tests with 3 skips. Stopped at MR-30. Camera compatibility remains unstarted.

Completed **MR-29 Multi-View + Multi-Modal RGB–Thermal Simulation** (`2026-12-13`, W&B [`r8w4sb31`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/r8w4sb31)): extended our verified `MR-22` 3D volumetric forest AOS simulator with physically independent paired RGB + Thermal rendering (forest-floor albedo, 3D cast canopy shadows, outdoor clothing vs. camouflage, lying/sitting/standing articulated poses, `100`/`200` trees/ha stands, `270–310 K` ambient temperature, warm-rock boulders & RGB clutter, terrain relief, and per-modality visibility) across `102` scenes (`12` calibration + `90` evaluation, `1,632` paired `512×512` views; zero retraining; canonical `MR-25`/`MR-28` unmodified; protected real-world `TEST` strictly hard-blocked) — implemented in [`src/forestpersons/mr29_multiview_multimodal_simulation.py`](src/forestpersons/mr29_multiview_multimodal_simulation.py), [`scripts/run_mr29_multiview_multimodal_simulation.py`](scripts/run_mr29_multiview_multimodal_simulation.py), and [`tests/test_mr29_multiview_multimodal_simulation.py`](tests/test_mr29_multiview_multimodal_simulation.py). **Key verified findings (all metrics strictly labeled synthetic):** (1) **Primary-source official 33k Gazebo Google Drive audit (`README.txt` rev `27_10_2023`):** verified the 6 monolithic `.7z` archives (`33,000` scenes) are **THERMAL-ONLY** (`pose_0..10_thermal.png` fixed `35 m` 1D linear aperture, zero RGB, zero depth, zero 2D bbox files), NOT downloaded, while mirroring its environmental ranges inside our paired volumetric RGB+T simulator; (2) **Synthetic-domain compatibility (`7/7` fixed checkpoints passed without retraining):** RGB `YOLO11s` (`AP25 0.574`), `LoRA MVR` (`0.542`), `Frozen MVR` (`0.516`) and Thermal `DinoUNet Pseudo` (`0.723`), `LoRA/Frozen MVR` (`0.723/0.662`), `YOLO11s` (`0.661`); (3) **Pooled `20%–85%` occlusion benchmark (`Systems A–H`, `RGB LoRA Full-MVR + Thermal DinoUNet Pseudo`):** all three MV+MM pipelines beat Thermal Geometric Multi-View (`Exact MR-25`: `FROC25 0.444`, `AP50 0.054`, `FP25 1.000`, `empty_rock_FP 1.333`) — **`F` (Max-Recall MV+MM)** reached **`FROC25 = 0.533 (+8.9 pp)`**, `AP50 = 0.305 (5.6×)`, **`FP25 = 0.000`**, and halved warm-rock empty FP (`1.333 → 0.667`) while rescuing `warm_rocks_occ40` (`0.000 → 0.444`); **`G` (Alignment-Tolerant WBF)** led `AP25 = 0.564 / R25 = 0.556 / FROC25 = 0.533` and was the **only** pipeline rescuing hot `310 K` near-isothermal summer (`0.000 → AP25 0.711 / FROC25 0.444`); **`H` (Max-Localization MM→MV)** led strict localization across every static regime (**`AP50 = 0.417 [7.7×]`, `FROC50 = 0.400 [6.0×]`**, `100/200` trees/ha `0.772/0.881`, `2 m` terrain relief `0.536`); (4) **High-altitude/wide-FoV `2×2` SAHI, blind spots & motion stress:** on pooled `50 m`/`70 m`/`75°` FoV, `2×2` SAHI lifted `FROC25` from `0.000–0.037 → 0.667` across `D/F/H`, and `F + 2×2 SAHI` eliminated thermal SAHI's FP explosion (`2.444 → 0.000`) while lifting `AP50` `7.2×` (`0.046 → 0.330`); `86%–100%` of `occ 20%–95%` misses sit in oracle physical blind spots; and `1.2 m/s` target motion collapsed sequential static AOS (`FROC25 0.000–0.111`, `1.33–2.67` ghost FPs), directly motivating upcoming **`MR-30` AOS Drone Swarm Simulation** (`https://doi.org/10.5281/zenodo.7472380`, registered, not started). Updated the 75-sheet cumulative workbook `LogXY_Benchmark_20261213_mr29.xlsx`, exported `14` CSVs + `mr29_summary.json`, generated `10` synthetic-labeled visualizations, and updated the 10-step active final roadmap, registry, and `docs/DATASETS.md`. See the [MR-29 Multi-View + Multi-Modal Simulation report](docs/reports/mr29_multiview_multimodal_simulation_2026-12-13.md).

Completed **MR-28 Simultaneous Multi-View and Multi-Modal RGB–Thermal Fusion** (`2026-12-13`, W&B [`pjtfkxn9`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pjtfkxn9)): combined unmodified **Exact Canonical MR-25** (`DinoUNet Pseudo 16C.7`, FP32 probability maps, `center_scale`, `F_mv_consensus`, `scale=0.65`, `N=16`, `R=5.5`) with the strongest **MR-07** multimodal fusion methods across **Zenodo 4024677 `RAW_lowresRGB`** (`3,089` calibrated RGB+T pairs, `564` unique `N=16` views, `40` verified reference viewpoints, `192` confirmed person GTs + empty `F8/F10`; zero retraining; zero new downloads; canonical `MR-25` untouched; protected `TEST` `F0–F7, F9, F11` strictly hard-blocked) — implemented in [`src/forestpersons/mr28_multiview_multimodal_fusion.py`](src/forestpersons/mr28_multiview_multimodal_fusion.py), [`scripts/run_mr28_multiview_multimodal_fusion.py`](scripts/run_mr28_multiview_multimodal_fusion.py), and [`tests/test_mr28_multiview_multimodal_fusion.py`](tests/test_mr28_multiview_multimodal_fusion.py). **Key verified findings (exact bit-for-bit MR-25 reproduction confirmed to 4 decimals: `LOSO R25 = 0.9750`, `FP25 = 0.3333`, `pooled FROC25@0.425 = 0.9948`, `AP50 = 0.3143`, `FROC50 = 0.0885`, `empty_FP = 0.0000`):** (1) **Strict dominance over Exact Canonical MR-25 (`Pipeline 2b`: unmodified Exact MR-25 + exact matched `N=16` AOS RGB Integral [`RGB LoRA Full-MVR`]):** with **`F_th_primary_rgb_rescue`**, reached **`LOSO R25 = 0.9883` (`+1.33 pp`)**, **`LOSO FP25 = 0.3333` (identical!)**, **`FROC25@0.425 = 0.9948` (preserved!)**, **`AP50 = 0.5558` (`+24.15 pp`)**, **`FROC50@0.425 = 0.2865` (`3.24×`)**, **`LOSO R50 = 0.7297` (`+17.83 pp`)**, and **`empty_FP = 0.0000`**; with **`E_wbf_align_tol`**, reached **`LOSO R25 = 0.9883`**, **`FROC25 = 0.9948`**, **`AP50 = 0.5847` (`+27.04 pp`)**, **`FROC50 = 0.3646` (`4.12×`)**, `AP75 = 0.0430`, and **`empty_FP = 0.0000`** (pure geometric MV RGB `Pipeline 2a E_wbf` also hit `AP50 = 0.6102 / FROC25 = 0.9948 / empty_FP = 0.0000` without integral rendering); (2) **Breakthrough strict localization (`Pipeline 1a`: `MM → MV` Box Consensus, per-view thermal-confidence-preserving RGB loc-refine → 16-view planar projection):** surged **`AP50` `0.3143 → 0.9080` (`+59.37 pp`, `2.89×`!)**, **`FROC50@0.425` `0.0885 → 0.8542` (`9.65×`!)**, **`LOSO R50` `0.5513 → 0.9288` (`+37.75 pp`!)**, `AP75 0.0000 → 0.0710`, and `mean_matched_IoU25` `0.505 → 0.669` across `6/6` scenes (`O4 AP50 = 1.000`) at **`0.000` empty-forest FP** (trading `-2.09 pp` `LOSO R25` `0.9750 → 0.9541`); (3) **Complementarity, view-count, alignment & SAHI:** RGB primarily drives full-body localization (`70` improved vs. `35` degraded boxes, `38` `IoU25→IoU50` crossings) and sub-threshold corroboration (`O5 R25 0.85 → 0.95`) rather than new RGB-only recovery (`1/192`); `MR-28` at `k=8` (`AP50 0.3535`) beats `MR-25` at `k=16` (`0.3143`), `D_geom_coverage` led at `k=2` (`+13.5 pp`) & `k=12` (`0.9896`) while `random` beat wide-baseline picks at `k=4, 8` on linear flights; uncorrected raw RGB (`-19.2 pp AP50`, `-26.6 pp R25`) and focal-plane depth errors (`d±0.5`, `-28..33 pp AP50`) are the largest geometric sensitivities; bounded `2×2` SAHI (`4.2×` slower) lifted `AP50` (`+4.2–10.0 pp`) but slightly hurt `FROC25` (`-0.5 pp`) and `FP25` (`+0.10`), confirming SAHI stays a high-altitude trigger; failed controls (`strict_and_agree`, `P1b_wbf`, `P3_joint` `0.702 R25`, symmetric FCOS/YOLO) honestly preserved. Updated the 73-sheet cumulative workbook `LogXY_Benchmark_20261213_mr28.xlsx`, exported all `17` CSVs + `mr28_summary.json`, generated `8` visualizations, and updated the master roadmap and registry. See the [MR-28 simultaneous multi-view multimodal report](docs/reports/mr28_multiview_multimodal_fusion_2026-12-13.md).

Completed **MR-07 Multi-Modal RGB–Thermal Fusion** (`2026-12-13`, W&B [`tirxjvx6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/tirxjvx6)): training-free multimodal RGB–thermal fusion study across all `8` SHA-256-verified fixed checkpoints (`3` RGB: `YOLO11s`, `Frozen/LoRA Full-MVR FCOS`; `5` Thermal: `YOLO11s`, `Frozen/LoRA Full-MVR FCOS`, `DinoUNet Pseudo 16C.7`, `DinoUNet Box 16C.7`; `0%` AOS training overlap; exact FP32 probability maps preserved; canonical `MR-25` untouched; protected `TEST` `F0–F7, F9, F11` strictly hard-blocked) on both verified non-TEST AOS representations — **Dataset A Integral** (`Zenodo 6382373` `432` balanced `Slice A` pairs: `378` `TRAIN` + `54` `VALID`, `2,268` GTs) and **Dataset B Raw** (`Zenodo 4024677` `40` rigid-rig reference viewpoints, `192` GTs + empty `F8/F10`) — implemented in [`src/forestpersons/mr07_multimodal_fusion.py`](src/forestpersons/mr07_multimodal_fusion.py), [`scripts/run_mr07_multimodal_fusion.py`](scripts/run_mr07_multimodal_fusion.py), and [`tests/test_mr07_multimodal_fusion.py`](tests/test_mr07_multimodal_fusion.py). **Key verified findings (leak-free `6-fold LOSO` + `TRAIN→VALID` at `<= 0.425 FP/image`, independent Platt score calibration):** (1) **Major strict-localization breakthrough via alignment-tolerant geometric WBF (`E_wbf_align_tol`) on heterogeneous `RGB LoRA Full-MVR + Thermal DinoUNet Pseudo`:** expanding undersized thermal-core silhouettes toward full-body RGB boxes surged **`AP50` `+23.08 pp` on Integral (`0.3194 → 0.5502`, `+72.3%`, `FROC50@0.425 0.0472 → 0.1548 [3.28×]`, `empty_FP 0.832 → 0.750`)** and **`+16.66 pp` on Raw (`0.3301 → 0.4967`, `+50.5%`, `FROC50@0.425 0.1094 → 0.2031 [1.86×]`, `AP75 0.0001 → 0.0319`)**, with **`642:8` (`80:1`)** per-person IoU win/loss on Integral (`het_frozen_pseudo`, `mean ΔIoU +0.0305`) and **`49:0`** on Raw (`het_lora_pseudo`); (2) **Honest split verdict on recall (`FROC25@0.425` / `LOSO R25`):** on Raw `4024677`, `F_th_primary_rgb_rescue` / `G_deployable_adaptive` edged unimodal `DinoUNet Pseudo` (`FROC25 0.8646 → 0.8750 [+1.04 pp]`, `LOSO R25 0.8352 → 0.8435 [+0.83 pp, CI 0.000..+0.025]`) via box/ranking refinement (`0` calibrated raw-RGB-only TPs); on Integral `6382373`, unimodal `DinoUNet Pseudo` still led pooled `FROC25@0.425` (`0.8400` vs. best fused `0.8095 [-3.04 pp]`), while fusion beat thermal on scene-disjoint `LOSO R25` (`0.6307 → 0.6656 [+3.50 pp]` w/ `F_veto` & `0.6622` w/ `E_wbf_align_tol`; `het_frozen_pseudo` `0.6493`, CI `[+0.006, +0.037]`) with genuine RGB-only complementarity (`45–63` RGB-only detections on Integral vs. `0` on Raw); (3) **Failed methods & Method H rejection:** strict AND (`C_agree`) crushed Raw recall (`0.835 → 0.085/0.448`), `D_weighted_rgb_primary` collapsed Integral `FROC25` (`0.186`), and training-free early/intermediate fusion failed decisively (`H1` 3-ch blend `-53.65 pp` `FROC25`, `empty_FP 6.30`; `H2` DINOv3 blocks `{3,6,9,12}` feature avg `-10.94 pp` `FROC25`, `empty_FP 7.40`, with person cosine sim lower than background `0.59–0.86 vs 0.61–0.89`), confirming late/geometric fusion is the valid training-free path; (4) **Prepared `MR-28` Pipelines 1–3** (not executed) carrying `RGB LoRA/Frozen Full-MVR + Thermal DinoUNet Pseudo` + `F_th_primary_rgb_rescue` / `E_wbf_align_tol` into `MR-28` without modifying canonical `MR-25`. Updated the 71-sheet cumulative workbook `LogXY_Benchmark_20261213_mr07.xlsx`, exported all `12` required CSVs + `mr07_summary.json`, generated `8` visualizations, and updated the master roadmap and registry. See the [MR-07 multimodal RGB–thermal fusion report](docs/reports/mr07_multimodal_rgb_thermal_fusion_2026-12-13.md).

Completed **MR-27A Comprehensive Official AOS Dataset Audit** (`2026-12-13`, W&B [`230htgy0`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/230htgy0)): primary-source audit of all **13** official AOS Data resources in `JKU-ICG/AOS/AOS Data/README.md` (live Zenodo API across 12 records, Figshare API `11836296`, official `README.md` files, `arXiv:2402.06991`, and local archives), bounded geometric & cross-modal verification on already-local non-TEST AOS assets (`O1–O6` + empty `F8/F10`; zero large downloads; zero retraining; protected `TEST` `F0–F7, F9, F11`, `test1376`, `test900` strictly hard-blocked), and lightweight `6`-viewpoint fixed-checkpoint compatibility check (NOT full `MR-07`/`MR-28`) implemented in [`src/forestpersons/mr27a_aos_dataset_audit.py`](src/forestpersons/mr27a_aos_dataset_audit.py), [`scripts/run_mr27a_official_aos_audit.py`](scripts/run_mr27a_official_aos_audit.py), and [`tests/test_mr27a_aos_dataset_audit.py`](tests/test_mr27a_aos_dataset_audit.py). **Key verified findings:** (1) **Zero new downloads needed for both `MR-07` & `MR-28`:** already-local `Zenodo 4024677` (`RAW_lowresRGB` + `YOLO.zip`) provides **`3,089` exact 1:1 calibrated `512×512` Sony A6000 `RGB_rect` ↔ FLIR `thermal_rect_meanAdj` pairs** across all `8` non-TEST flights sharing the **exact same COLMAP world frame** (`||C_rgb - C_th|| = 0.0000 m`, constant **`R_rel = 0.8896° ± 0.00004°`**) and identical virtual pinhole `K_rect` (`fx=fy=538.947`, `50.815°` FoV), plus `1.95M` sparse `COLMAP/points3D.txt` points (`z_span` `0.83–1.56` open `O1–O6` vs `5.16–7.43` forest `F8/F10`) and `40` verified reference viewpoints (`192` confirmed person GTs). Exact rotational homography $H_{\text{th}\to\text{rgb}} = K_{\text{rect}} R_{\text{rgb}} R_{\text{th}}^T K_{\text{rect}}^{-1}$ was sign-verified via 16-bit interior smoothed edge-NCC (`2.8–4.1 px` residual vs `8.6–12.1 px` inverse sign), while already-local `Zenodo 6382373` (`Integral Images`) provides **`4,266 / 4,266` (`100%`)** exact filename- and byte-identical `.txt`-label RGB↔Thermal integral pairs (`3.16 px` median edge shift); (2) **Primary-source catches across the other 11 datasets:** `#2 Reciprocal Visibility` has a broken duplicate README link (`10210035`) and no public archive; `#4 Stereoscopic Depth` (`8423145`) explicitly reports computational stereo failed through foliage (no person boxes); `#9 Combined Person Classification` (`5013640`) is redundant with local `4024677`/`6382373`; `#10 Autonomous` (`4349220`) is thermal-only (useful future camera/search reference for `MR-27B`); `#1`/`#6` are sim-only; `#13 Nesting Observation` is bird-nest inventory only; (3) **Lightweight 6-VP compatibility check & FCOS vs. Dino U-Net comparability:** raw single-view `H`-warped RGB suffers severe nadir camouflage-net occlusion (`R25@src = 0.000–0.024`, `cand_ceil = 0.049–0.146`), whereas **AOS integral RGB (`6382373`) unlocks RGB DINOv3 sensitivity `4.6–4.7×`** (`rgb_lora_full_mvr cand_ceil 0.146 → 0.667`, `R25@src 0.214 @ 0.83 FP/img`; `rgb_frozen_full_mvr 0.122 → 0.571`) alongside `dino_unet_pseudo_16c7` (`0.951` single/integral thermal), confirming asymmetric/confidence-weighted fusion and integral/multi-view RGB are critical for `MR-07`/`MR-28`; symmetric RGB+T comparisons cover `YOLO11s` and `Frozen/LoRA Full-MVR FCOS`, while `DinoUNetInspired` (no trained RGB checkpoint exists) enters as best-per-modality heterogeneous fusion under identical splits and FP budgets. **Updated Active Final Roadmap:** `MR-22 [DONE] → MR-27A [DONE] → MR-07 [Mandatory] → MR-28 [Mandatory] → MR-27B [UAV Camera & AOS Integration] → MR-13 [Final Consolidation] → Final Model/Pipeline Selection → MR-15 [Handover] → Completion` (HPC training, full-dataset training, quantization, latency optimization, and edge deployment are now archived outside active scope per supervisor direction while preserving all prior artifacts/configs). Updated the 69-sheet cumulative workbook `LogXY_Benchmark_20261213_mr27a.xlsx`, generated `6` visualizations, exported all required CSVs/JSON, and updated the master roadmap, registry, `docs/DATASETS.md`, and HPC docs. See the [MR-27A official AOS dataset audit report](docs/reports/mr27a_official_aos_dataset_audit_2026-12-13.md).

Completed **MR-22 AOS Simulation, Occlusion Limits and Search-Coverage Uncertainty** (`2026-12-12`, W&B [`9t8ss48p`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/9t8ss48p)): official simulator & void-point feasibility audit (`JKU-ICG/AOS`, MIT WebGL `tensorware/aos-simulation`, Linux/Apptainer `bostelma/gazebo_sim`, `13.20 GB` `DeepForest` Zenodo `14748447`, and `arXiv:2611.04548` *Predicting Void Points* — verified `0` public GitHub/Zenodo code/weights; zero large datasets downloaded; portable SLURM/Apptainer cluster config added at [`configs/hpc/mr22_gazebo_sim_cluster.sh`](configs/hpc/mr22_gazebo_sim_cluster.sh)), controlled 3D volumetric voxel-ray-cast occlusion benchmark (`0%–95%`, `N=1..32`, `R=2.0..5.5 m`, `alt=20..70 m`, `FoV=30°/50°/75°`, low-contrast/standing/moving/pose-error/warm-rock stress regimes; zero retraining; protected `TEST` hard-blocked), Oracle vs. Deployable search-coverage blind-spot study, and adaptive viewpoint selection (`A–E` vs. separated Oracle) implemented in [`src/forestpersons/mr22_simulation_coverage.py`](src/forestpersons/mr22_simulation_coverage.py), [`scripts/run_mr22_simulation_coverage.py`](scripts/run_mr22_simulation_coverage.py), and [`tests/test_mr22_simulation_coverage.py`](tests/test_mr22_simulation_coverage.py). **Key verified findings:** (1) **Geometry & search-coverage uncertainty:** strictly separating `volumetric_veg_density`, `projected_canopy_coverage`, and `target_specific_occlusion` proved `Simple FoV` falsely reports `100%` coverage even when `64.5%` (`occ_75`) to `90.8%` (`occ_95`) of ground cells have `0` unobstructed rays; deployable label-free multi-view parallax risk (`U_dep`) accurately flags blind spots under sparse/moderate canopy (**`AUROC 0.961 [occ_20] / 0.882 [occ_40]`, `Spearman ρ = 0.700`**) but **breaks down at `≥75%` closed canopy (`AUROC 0.497 → 0.236`)** where uniform cool foliage suppresses inter-view variance (explaining why explicit 3D depth/void labels are needed at closed canopy); (2) **Operational detection limits (`occ_00` compatibility `FROC25=1.000` across all `5` verified thermal checkpoints):** Exact Canonical MR-25 (`DinoUNet Pseudo`) leads static occlusion (`FROC25 1.000→0.778 [60%]→0.556 [75%]→0.333 [85–95%]` vs Single `0.000` at `85%`, with **`83%–100%` of misses inside oracle blind spots**), stays resilient under `0.35 m / 0.8°` pose noise (`FROC25 0.667` vs Integral `0.333` & collapsed `SAAI-D 0.000`), and rescues `YOLO11s` from integral blur; **orthogonal scale collapse at `70 m` altitude, `75°` FoV, and `standing` poses drops full-frame `A/B/C` to `0.000`**, rescued immediately by **`2×2` SAHI (`E`: `0.444` at `70 m`, `0.778` at `75°`, `0.333` standing)**, while `1.2 m/s` motion collapses static multi-view `B/C/D` to `0.000`; (3) **Adaptive viewpoint selection (`occ=75%, k=1..16`):** strictly deployable **`D_geom_coverage`** (`7.96 ms`) tracks the Oracle upper bound within `0.2–0.4 pp` (`k=8` clear `35.5%` vs Oracle `35.9%`, beating Random `30.8%` by `+4.7 pp`), whereas `E_uncertainty_adaptive` (`192 ms`) gives no edge over `C_baseline_diverse` (`34.9%`) under closed `75%` canopy, and incremental visibility flattens past `k=8–12`. Updated the 67-sheet cumulative workbook `LogXY_Benchmark_20261212_mr22.xlsx`, generated `8` visualizations, and updated the master roadmap, registry, and HPC docs. See the [MR-22 simulation & search-coverage report](docs/reports/mr22_simulation_occlusion_coverage_2026-12-12.md).

Completed **MR-21 Synthetic Aperture Anomaly Imaging (SAAI) for Through-Foliage SAR Detection** (`2026-12-12`, W&B [`jxg2kvgq`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/jxg2kvgq)): bounded reproduction of Nathan & Bimber (2023) (`10.3390/rs15184369`, `arXiv:2304.13590`, official Zenodo `7867080` `Data.zip` `123,321,012` B MD5 `5a5514df...` CRC `OK`), controlled 3D synthetic AOS diagnostics (`RGB` & `Thermal`, `30/55/75%` density, shaded/sunlit, non-person anomalies, empty forests, pose errors), real calibrated AOS `TRAIN+VALID` comparison of Approaches `1–7` against **exact canonical MR-25** across all `6` verified thermal models (`40` viewpoints, `192` confirmed person GTs + empty `F8/F10`), Approach `8` anomaly-guided selective SAHI on `POP cal200 → dev200`, and `ForestBelongings` non-person confusion audit (`214` non-TEST dev images; zero retraining; protected `TEST` splits hard-blocked; Weitefeld Zenodo `15848419` deferred) implemented in [`src/forestpersons/mr21_saai.py`](src/forestpersons/mr21_saai.py), [`scripts/run_mr21_saai_through_foliage.py`](scripts/run_mr21_saai_through_foliage.py), and [`tests/test_mr21_saai.py`](tests/test_mr21_saai.py). **Key verified findings:** (1) **Zenodo `7867080` audit & covariance conditioning:** confirmed `Data.zip` contains ONLY `6` simulated RGB scenarios (`{cloudy, sunny} × {300, 400, 500}` trees/ha; `0` real field, `0` thermal/multispectral, `0` camera poses, `0` GT masks/person boxes, `0` Python code in official repo), reproduced `mean(Rx_images) ≈ official SAAI.png` (`MAE 0.27–0.71 / 255`), and proved official `integral.png` is rank-deficient (`λ_min=0`, `cond_raw=inf`, stabilized to `4.79–14.12` at ridge `ε=1e-3`); (2) **Exact MR-25 remains unchallenged on real AOS thermal (`DinoUNet Pseudo 16C.7` reproduced bit-for-bit: `LOSO R25 = 0.9750`, `FP25 = 0.3333`, `R50 = 0.5514`, `pooled FROC25@0.425 = 0.9948`, `AP25 = 0.9837`, `empty_FP = 0.000`):** adding SAAI reranking (`5a/5b`) or non-destructive rescue (`6`) added **`+0.0000` LOSO R25** at `+416.21 ms/vp` overhead, and proposal-first gating (`7`) hurt `-14.9 pp` (`0.8260`, `+1/-36` TPs); however, **continuous thermal SAAI (`4: D_continuous_rx_then_integrate`, adapted 1D warm-target RX)** proved a strong zero-shot baseline (`LOSO R25 = 0.7780`, `FROC25 = 0.8021`, `AP25 = 0.8981`, `empFP = 0.400`), crushing binary SAAI `C` (`0.4510`, `+32.7 pp`) and infeasible `A/B` (`0.0000`, `6/6` infeasible folds) and boosting weaker detectors (`box_mask 0.173→0.347`, `Frozen MVR 0.134→0.313`, `LoRA MVR 0.105→0.246`, `YOLO11s 0.378→0.399`), while MAD-normalized `E` collapsed empty-forest FP (`0.800`); (3) **Approach 8 (Anomaly-Guided Selective SAHI on `POP dev200`):** `Sel_3x3_top4_plus_FF` (`134.4 ms`, **`-42.8%` latency** vs `Full_3x3_plus_FF` `234.8 ms`) **beat `Full_3x3_plus_FF` on `FROC25@0.425` (`0.3579` vs `0.2970`, `+6.1 pp`) and `small_R25` (`0.2267` vs `0.2133`)**, and `Sel_2x2_top2_plus_FF` (`86.5 ms`, `-25.2%`) retained `85.0%` of `Full_2x2_plus_FF` (`0.3856` vs `0.4539`, `115.7 ms`, still Pareto-best); (4) **Critical negative finding — RGB RX amplifies `ForestBelongings` confusion:** keeping `27` confirmed `person` boxes separate from `478` belongings across `214` dev images, RGB RX fired at `p90 ≥ 0.50` on **`97.2%` of `clothes`** (higher than `person 70.4%`!), `63.9%` `gloves`, `59.6%` `shoes`, `46.7%` `bag`; pure RX triggered `56.4` alerts/img (`1.509` belonging FP/img, `3.7%` person R25), and RX boosting (`α=0.20`) increased belonging FPs on all `3` supervised RGB detectors (`YOLO11s 0.570→0.804 [+41%]`, `Frozen MVR 1.262→1.393`, `LoRA MVR 1.257→1.402`). Updated the 65-sheet cumulative workbook `LogXY_Benchmark_20261212_mr21.xlsx`, generated `8` visualizations, and updated the master roadmap, registry, and HPC docs. See the [MR-21 SAAI report](docs/reports/mr21_saai_through_foliage_2026-12-12.md).

Completed **MR-26B MR-25 Baseline Reconciliation and Small-Target Dino U-Net SAHI Optimization** (`2026-12-12`, W&B [`pf4qou3f`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/pf4qou3f)): reconciled the MR-25 vs. MR-26 AOS baseline discrepancy bit-for-bit, evaluated matched small-component rescue (`Arms A–E`) on top of exact MR-25, and benchmarked higher-resolution (`384×480`, `512×640`) vs. segmentation-specific SAHI tiling (`2×2`, `3×3`, `Full+2×2`; Box-WBF vs. Hann-feathered probability-map stitching) on `POP` (`calibration200 → development200`; zero retraining; zero downloads; protected `TEST` splits hard-blocked) in [`src/forestpersons/mr26b_reconciliation_sahi.py`](src/forestpersons/mr26b_reconciliation_sahi.py), [`scripts/run_mr26b_reconciliation_and_sahi.py`](scripts/run_mr26b_reconciliation_and_sahi.py), and [`tests/test_mr26b_reconciliation_sahi.py`](tests/test_mr26b_reconciliation_sahi.py). **Key verified findings:** (1) **Exact MR-25 reproduction & causal reconciliation (`0.6346 → 0.9750`):** Step 5 reproduced MR-25's exact `F_cons_rescue_N16_R55_orig_ctr` to 4 decimals from live FP32 maps (`dino_unet_pseudo_mask`: **`LOSO R25 = 0.9750`**, **`FP25 = 0.3333`**, **`R50 = 0.5514`**, **`pooled FROC25@0.425 = 0.9948`**, **`AP25 = 0.9837`**, **`empty_FP@sel = 0.000`**, `0/6` infeasible folds; `mr23_arm_c`: `0.9633 / 0.6000 / 0.9740`), decomposing MR-26's gap into `baseline_length_scale=1.5` vs `0.65` & `assoc=0.20/20px` vs `0.25/18px` (`+23.22 pp` LOSO `R25`), coarse 10-pt threshold grid + silent `0.90` fallback vs exact atomic sweep (`+11.49 pp`), and FP16 probability quantization vs FP32 (`-28.6%` `FP25`, `empty_FP 0.150→0.000`, `FROC25 0.9844→0.9948`); (2) **Critical correction — matched small-component rescue (`Arms B–E`) does NOT beat Exact MR-25 (`Arm A`):** on top of exact MR-25, `ma=32/16/8` added zero `LOSO R25` gain across all 3 checkpoints while raising `pseudo` `LOSO FP25` `0.3333→0.5333` and dropping `R50` `0.5514→0.4404` (`E_conf_dep` dropped to `0.8542`), so **`A_exact_mr25` stays canonical**; (3) **Breakthrough POP segmentation SAHI results:** across all `542` `POP dev200` GTs, `D_3x3_M2_prob_hann` (`222.7 ms/img`, `2322 MiB`; Hann feathering cut seam discontinuity `~2×` vs mean/max) slashed `missing_activation` by **`76%–83%`** (`pseudo 147→35`, `box 173→30`, `arm_c 138→30`) and surged `DinoUNet Pseudo` **`FROC25@0.425` `3.26×` (`0.1292→0.4207`)**, **`AP25` `3.59×` (`0.1295→0.4655`)**, **`R25` (`0.1513→0.5590`)**, **`50 m FROC25` (`0.009→0.448`)**, **`70 m R25` (`0.000→0.325`)**, and **`small_R25` (`0.000→0.307` [`0.347` w/ Mode F])**, while `2×2` tiling (`95.4–121.4 ms`, `1314 MiB`) doubled full-image `512×640` (`0.402` vs `0.201`, `70 m 0.233` vs `0.000`) by keeping tiles at trained `256×320` scale, and **`Box-WBF` (`M1`)** gave tighter FP transfer (`pseudo D_3x3_M1 FP25=0.485`, `box 0.395 <= 0.425`) and beat `M2` on `arm_c` (`0.360` vs `0.221`) and `box`. Updated the 63-sheet cumulative workbook `LogXY_Benchmark_20261212_mr26b.xlsx`, generated `8` visualizations, and registered `MR-26B` in the master roadmap, registry, and HPC docs. See the [MR-26B reconciliation & SAHI report](docs/reports/mr26b_mr25_reconciliation_and_pop_sahi_2026-12-12.md).

Completed **MR-26 Small-Target Adaptive Post-Processing and Inference HPO** (`2026-12-12`, W&B [`l84tk8om`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/l84tk8om); prior aborted `candidate_id` filter run `c1xpedfc`): controlled within-checkpoint fixed-area ablation (`min_area ∈ {1, 4, 8, 16, 24, 32, 48, 64, 96}`), 6-stage small-target failure decomposition, calibration-only HPO comparing adaptive filtering methods `A–E`, cross-dataset transfer audit, and multi-view (`Method F`, MR-25) & temporal (`Method G`, MR-20B, strictly observed-only) small-component rescue across `3` SHA-256-verified fixed `DinoUNetInspired` checkpoints (`dino_unet_pseudo_mask`, `dino_unet_box_mask`, `mr23_arm_c`; zero retraining; zero downloads; protected `TEST` partitions hard-blocked) on `ForestPersonsIR` (`cal100→val600`, reusing Phase 16C.7 FP32 maps), `POP` (`cal200→dev200`), `AOS TRAIN+VALID` (`40` calibrated viewpoints + `564` `N=16, R=5.5` views), `MR-20A` synthetic sequences (`4 cal→4 eval`), and unannotated real `IAOS Figure 5` ROI diagnostics — implemented in [`src/forestpersons/mr26_adaptive_postproc.py`](src/forestpersons/mr26_adaptive_postproc.py), [`scripts/run_mr26_small_target_hpo.py`](scripts/run_mr26_small_target_hpo.py), and [`tests/test_mr26_adaptive_postproc.py`](tests/test_mr26_adaptive_postproc.py). **Key verified findings:** (1) **Causal resolution of MR-20A real `IAOS Figure 5` hypothesis:** within-checkpoint ablation proved `min_area = 64` caused `100%` of the `0.000` collapse on both Otsu pseudo-mask models (`dino_unet_pseudo_mask` rose `0.000 [64] → 0.750 [32] → 0.950 [16]`; `mr23_arm_c` fell `0.650 [32] → 0.000 [64]`), while solid `box_mask` stayed `0.800` at `64` due to `~2.4×` larger pixel fill; (2) **Six-stage failure decomposition proves `min_area` is NOT the sole bottleneck:** on `ForestPersonsIR val600` baselines already detect `592–599/600` (`<=2` area misses), on `AOS` `min_area=64` causes `61.1%` (`11/18`) of `pseudo`'s misses (`0` on `arm_c`; `72%` of `box` misses are `poor_box_conversion`), and on high-altitude `POP dev200` (`261` small GTs) **`47%–67%` of small misses fail upstream (`missing_activation`/`low_mask_prob`)** at `256×320`, confirming SAHI tiling/higher resolution is required alongside area adaptation; (3) **`Method F` (MR-25 multi-view small-component rescue) delivered the strongest operational win:** on `AOS` strict `6-fold LOSO`, `F_mv_rescue_a16` (`+1.44 ms/vp`) lifted `dino_unet_pseudo_mask` `LOSO R25` **`0.6312 → 0.7187` (`+8.75 pp` at `FP25 = 0.233 <= 0.30` budget, `pooled FROC25 = 0.8750`)** and `F_mv_rescue_a4` reached `0.7270` (`FP25 = 0.333`), while `mr23_arm_c` (`min_area=32`, `0` area misses) stayed best at `mr25_base_mv` (`0.6005`, `FROC25 0.8802`); (4) **Honest negative/transfer findings:** canonical Phase 16C.7/MR-23 presets must be preserved on `ForestPersonsIR` (re-tuning on single-seq `cal100` overfitted `val600 FP25` to `0.72–3.12`), no single dataset-agnostic preset transferred `IR → POP/AOS` (`2.4–11.8 FP/img`; though `POP`-calibrated `C_cal_res_norm` transferred cleanly back to `IR val600` at `R25 0.980–0.995 / FP25 0.072–0.365`), complex `D/E` matched simpler `B/C` (`E` trimmed `-0.04–0.065 FP/img` on `POP`), and stationary-camera `Method G` temporal rescue inflated empty foliage clutter (`empty_FP 4.42→7.50` on `pseudo`, `0.96→6.25` on `arm_c`), proving spatial multi-view parallax (`Method F`) beats stationary temporal confirmation. Updated the 61-sheet cumulative workbook `LogXY_Benchmark_20261212_mr26.xlsx`, generated `8` visualizations, and updated the master roadmap, experiment registry, and HPC docs. See the [MR-26 small-target HPO report](docs/reports/mr26_small_target_adaptive_postproc_2026-12-12.md).

Completed **MR-20B Through-Foliage Tracking with Airborne Optical Sectioning** (`2026-12-12`, W&B [`ef2ldz30`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ef2ldz30)): bounded reproduction of Nathan, Kurmi, Schedl & Bimber (2022) (`10.34133/2022/9812765`, Zenodo `5680949`) and spatiotemporal 10-camera 1D-array SAR tracking study (`RX` + `T0`–`T6`, including real cached frozen DINOv3 ViT-S/16 crop embeddings for `T6`; zero retraining; protected `TEST` untouched; zero fabricated annotations on real imagery; action-free DINO-WM not repeated) implemented in [`src/forestpersons/mr20b_tracking.py`](src/forestpersons/mr20b_tracking.py), [`scripts/run_mr20b_through_foliage_tracking.py`](scripts/run_mr20b_through_foliage_tracking.py), and [`tests/test_mr20b_tracking.py`](tests/test_mr20b_tracking.py). **Key verified findings:** (1) **Zenodo `5680949` (`data.zip`, `360.64 MB`, MD5 `74d4f261...`, CRC `OK`) audit & real `SET1`–`SET20` spatial comparison:** verified `20` independent synchronized 10-camera RGB snapshot sets (`220` PNGs: `10` shaded + `10` bright; `C4`-vs-`Integral` shift `0.00 px`; inter-set NCC median `0.1529`) with **zero videos, zero calibration/poses, zero timestamps, and zero GT annotations** (confirmed no ForestPersons RGB Dino U-Net checkpoint exists). AOS integration cut pixel-level RX clutter **5.9×** (`12.10 → 2.05` components/img; shaded `18.60 → 1.90`, strictly keeping paper `42%→97%` pixel anomaly precision separate from person recall/MOT) and strongly lifted all `3` SHA-256-verified RGB person detectors (`Frozen MVR` sets w/ `>=1` det `50%→95%`, `LoRA MVR` `55%→95%`, `YOLO11s` `90%→100%` with `3.6×` top-conf `0.157→0.564`; only `9.1–18.8%` overlap w/ RX blobs); (2) **Controlled 10-camera 1D-array synthetic spatiotemporal benchmark (`4 cal → 4 eval`, `96` eval frames, `216` GT person-frames, crossing trajectories, prolonged occlusion, wind, jitter, static colorful clutter, empty controls):** combining MR-25 geometric multi-view detection with ByteTrack-inspired temporal tracking (**`T5_mv_rescue_track`**, `1.40 ms/frame`) outperformed both single-view tracking (`T3_single_bytetrack`: `obs_R25 0.4861`, `IDF1 0.6148`) and spatial-only `T0_mv_rescue` (`obs_R25 0.8935`, `IDF1 0.0420`, `IDSW 184`) — reaching **`obs_R25 = 0.9120`** (`+1.85 pp` at identical `0.344 FP/frame`), **`obs_R50 = 0.8704`**, **`obs_IDF1 = 0.9121`**, **`obs_HOTA = 0.8734`**, **`obs_MOTA = 0.8241`**, **`IDSW = 4`**, **`Frag = 7`**, **`100%` occlusion reacquisition**, and **`0.972` stationary-person recall** (strictly separating Kalman-extrapolated `pred_R25 = 0.9583 / pred_IDF1 = 0.9380`); (3) **Honest negative/nuanced findings:** unsupervised `RX_Single/Integral+Kalman` failed SAR FP budgets (`FP 4.260/1.052`, `empty_FP 1.917/0.958`, `16.3f` persistent false tracks on static non-person anomalies); real frozen DINOv3 crop embeddings (`T6`, `+6.27 ms/frame`) gave zero extra `IDSW` gain over `T5` on clean multi-view tracks and slightly hurt occluded single-view `IDF1` (`0.5929` vs `0.6148`); and `min_hits=1` raised empty-scene FP slightly (`0.542→0.750`, mitigated to `0.667` at `cal<=0.30`). Registered deferred future small-target segmentation HPO study **`MR-26`** (not executed), updated the 59-sheet cumulative workbook `LogXY_Benchmark_20261212_mr20b.xlsx`, generated `8` visualizations, and updated the master roadmap, registry, and HPC docs. See the [MR-20B tracking report](docs/reports/mr20b_through_foliage_tracking_2026-12-12.md).

Completed **MR-20A Inverse Airborne Optical Sectioning (IAOS) for Moving-Person Detection** (`2026-12-12`, W&B [`n14ym0om`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/n14ym0om); prior aborted key/table/summary runs `quewycl3`, `m5jyr59a`, `j93i52vv`): bounded reproduction of Nathan, Kurmi & Bimber (2022) (`10.3390/drones6090231`, `arXiv:2207.13344`, Zenodo `6966437`) and downstream SAR evaluation across `6` SHA-256-verified fixed thermal checkpoints (zero retraining; protected `TEST` untouched; action-free DINO-WM not repeated; re-verified **`MR-19` `arXiv:2606.19985` remains `CONDITIONALLY_BLOCKED_NO_PUBLIC_CODE`** as of `2026-12-12`) implemented in [`src/forestpersons/iaos.py`](src/forestpersons/iaos.py) and [`scripts/run_mr20a_iaos_moving_person.py`](scripts/run_mr20a_iaos_moving_person.py). **Key verified findings:** (1) **Zenodo `6966437` (`IAOS.zip`, `79.20 MB`, MD5 `1247815f...`) audit & real reproduction:** verified `6` thermal sequences (`166` `R==G==B` PNG frames) with **zero verified person bounding-box annotation files** (zero labels fabricated), uncovered the official `Paper_Results` lexicographic-before-natural sorting bug on `Figure3*`/`Figure4*` (`SSIM 0.402–0.831`), verified post-integral vs. official per-frame Radon agreement (`SSIM 0.836–0.926`, `12–19×` faster), and reproduced ROI-DIRECT CNR gains on `Figure5_LinearMotion` (`5.91 → 8.36`, avg `2.00`) and `Figure5_NonlinearMotion` (`2.63 → 5.87`). On unannotated real `Figure5` tracked-ROI diagnostics, `MR-23 Arm C` (`min_area=32`) rose `0.3 → 0.7` with IAOS+Radon (off-ROI `1.0 → 0.3`) while `DinoUNet Pseudo (16C.7)` (`min_area=64`) missed tiny `20×20` targets (`0.0`), and MR-25 temporal dual fusion `E_dual_W16` lifted `YOLO11s` `0.4/0.3 → 0.9/0.9` (`0.0` off-ROI) and `LoRA` `0.4 → 1.0` (Linear); (2) **Sequence-disjoint controlled synthetic thermal SAR (`4 cal → 4 eval`, `65–75%` occlusion, moving + stationary targets, wind & jitter):** uncompensated temporal averaging (`B`) destroyed moving-person recall (`0.000` across `6/6`), whereas IAOS+Radon (`W=32`) lifted `LoRA Full-MVR` `mov_FROC25@0.425` **`0.000 → 0.6667`** (`AP25 0.6710`, `FP25 0.000`, `empty_FP 0.0`; deployable blind `D W16 0.4444`), `DinoUNet Box C W32` `0.000 → 0.6111` (`174 ms`), `Frozen D W32` `0.000 → 0.5556`, `DinoUNet Pseudo` `0.1667 → 0.5000`, and `MR-23 Arm C` `0.0556 → 0.5000`, while `YOLO11s` only recovered via `E3_dual_W32` (`0.3333`); (3) **Critical negative/safety findings:** pure IAOS (`W ≥ 8`) collapsed **stationary-person recall (`stat_R25`) to `0.000`** across `6/6` detectors (proving a parallel single-frame stationary pathway is mandatory), ForestPersonsIR source thresholds failed to transfer (`FP 2.8–4.0`), and blind velocity estimation failed under `75%` occlusion + slow `0.55 m/s` speed + wind. Updated the 57-sheet cumulative workbook `LogXY_Benchmark_20261212_mr20a.xlsx`, generated `8` visualizations, and registered `MR-20A` under `MR-20` in the master roadmap, registry, and HPC docs. See the [MR-20A IAOS report](docs/reports/mr20a_iaos_moving_person_2026-12-12.md).

Completed **MR-25 Geometric Multi-View Person Detection and Detection-Level Fusion** (`2026-12-12`, W&B [`2buwj9cj`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2buwj9cj); prior aborted setup/cache runs `u9843olp`, `40smh6st`, `6g1l9d5x`, `70zfhrbv`, `u1x5cixk`, `r028713n`, `cvcrhuk4`): bounded geometric multi-view pilot extending MR-08/MR-17/MR-18 on already-local AOS `TRAIN+VALID` calibrated imagery (`O1–O6` positive + empty `F8/F10`; `40` reference viewpoints, `192` viewpoint-level GT annotations [not distinct physical individuals], `1,594` unique source frames cached; zero retraining; zero downloads; protected `TEST` `F0–F7, F9, F11` strictly excluded; approximate planar SFP projection explicitly distinguished from 3D detection) implemented in [`src/forestpersons/mr25_multiview_fusion.py`](src/forestpersons/mr25_multiview_fusion.py) and [`scripts/run_mr25_geometric_multiview_detection.py`](scripts/run_mr25_geometric_multiview_detection.py). **Key verified findings:** (1) **Detection-level geometric fusion outperformed BOTH Single-view (`A`) AND Image-level Integral AOS (`B/C1/C2`) across all `6/6` fixed thermal detectors in strict `6-fold LOSO` evaluation**: `DinoUNetInspired` Thermal Pseudo-Mask (`16C.7`) rose from `LOSO R25 = 0.8352` (`A`) / `0.8862` (`C2 N=96`) to **`0.9750` (`F_cons_rescue_N16_R55`, lower `FP25 0.333`, `R50 0.5513`, `AP25 0.9682`; pooled `FROC25@0.425 = 0.9948` [`191/192`], `+18/-1` net `+17` TPs, `420.4 ms/vp` [`1.87×` faster than `C2`]; `E_proj_wbf_N16_R55` reached `AP25 0.9878` and **`0.0` empty-scene FP** vs `7.2` single-view)**; `MR-23 Arm C` rose from `0.6162 / 0.7946` to **`0.9633`** (`VALID/O6 FROC25 0.9091`); **`Thermal YOLO11s`** was rescued from integral-blur collapse (`LOSO R25 0.2176 A / 0.0660 C1 → 0.4267 F_cons_strict_N4_R35`, `AP50 0.4188`, `111.9 ms/vp`, `195 ms/net TP`); and `LoRA/Frozen Full-MVR` and `DinoUNet Box-Mask` gained `+14.5` to `+26.3 pp` `LOSO R25`; (2) **Controlled ablations & negative findings:** synthetic validation confirmed `0.00 px` on-plane accuracy, `100%` single-gap rescue vs `0%` strict consensus, and `21.4 px` off-plane height parallax (`h=1.5 m`); on real AOS, **MR-18C GLV pose correction did NOT help detection association** (`16/18` pairs slightly worse, `+0.4–0.8 px` center drift, `+729 ms/vp`), naive `D_proj_nms` exploded empty-scene FP (`7.2 → 72.4`), wider baseline (`R=5.5`) mattered far more than redundant views (`N=32`), and `corners` projection boosted tight-mask `AP50` by `+10.9–16.0 pp` (`0.328 → 0.488` on `dino_unet_pseudo`). Updated the 55-sheet cumulative workbook `LogXY_Benchmark_20261212_mr25.xlsx`, generated `8` programmatic visualizations, and updated the master roadmap, experiment registry, and HPC docs. See the [MR-25 geometric multi-view detection report](docs/reports/mr25_geometric_multiview_detection_2026-12-12.md).

Completed **MR-24 Historical Search-and-Rescue (SAR) Benchmark Re-evaluation** (`2026-12-12`, W&B [`qh93g40r`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/qh93g40r); prior aborted path/manifest/key runs `qlai6tml`, `03b9m50y`, `txsce7yh`): bounded saved-prediction audit across **`49` non-TEST historical runs** (`49/49` exact AP/AP50/AP75/Recall/FP reproduction passed; zero retraining; zero new inference; protected `TEST` splits `test1376`, `protected_test900`, `AIResQ`, `AOS TEST`, `ForestPersons test.json` hard-blocked and cited read-only without recomputation) using [`src/forestpersons/mr24_sar_audit.py`](src/forestpersons/mr24_sar_audit.py) and [`scripts/run_mr24_historical_sar_reevaluation.py`](scripts/run_mr24_historical_sar_reevaluation.py). **Key verified findings:** (1) On **RGB `holdout1200`** (`10,000` paired 50-folder bootstrap resamples), relaxing IoU75 → IoU50 → IoU25 shrinks the `YOLO11s − Frozen Full-MVR` gap by **`93.5%`** from `AP75 +35.06 pp [+28.66, +40.91]` → `AP50 +8.94 pp [+4.51, +13.35]` → **`AP25 +2.29 pp [-0.25, +5.04]`** and `FROC@0.425` from `+6.84 pp` → **`+2.26 pp [-0.82, +5.33]`** (`94.46%` vs `92.20%`, 95% CI includes zero; `LoRA − Frozen` remains null `+0.20 pp`), while `YOLO11s` still stays #1 under heavy `vis=20%` vegetation (`AP25 0.7477 / R25 85.34%` vs Frozen `0.6088 / 72.14%`) and low-data `Clean-B400` (`+13.22 pp AP25`); (2) **Localization error decomposition proves DINOv3 misses are predominantly imperfect boxes & ranking, not missed people**: `90/238` (`37.8%`) of RGB Frozen IoU50 misses are already detected at `0.25–0.50 IoU` (`58.9%` undersized `<0.67×`, `76%` in occluded `vis=20/40`), and only **`5/1,461` (`0.34%`)** lack a saved `IoU≥0.25` candidate (vs `44 [3.01%]` for YOLO); (3) On **Thermal `ForestPersonsIR val600`**, `Frozen t1000/t3000` (`FROC25@0.425 = 100.0%`, `FP25 = 0.223`) and `DinoUNetInspired Box-Mask (16C.7)` (`AP25 = 0.9871`, `R25 = 99.83% @ FP25 = 0.207`, `24.1 ms/img`) lead at matched FP, while on **cross-domain AOS `MR-18A` Slice A**, `DinoUNetInspired Pseudo (16C.7)` surges to **`AP25 = 0.8535 / R25 = 94.40%` (`+877` recovered people)** ahead of `LoRA` (`0.6748`), `Frozen` (`0.6016`), and collapsed `YOLO11s` (`0.0011`). Updated the 53-sheet cumulative workbook `LogXY_Benchmark_20261212_mr24.xlsx`, generated `8` programmatic visualizations, registered `MR-24` in the master roadmap and experiment registry, and updated `docs/EVALUATION.md`. See the [MR-24 historical SAR re-evaluation report](docs/reports/mr24_historical_sar_reevaluation_2026-12-12.md).

Completed **MR-23 Controlled Thermal Pilot** (`2026-12-11`, W&B [`etloizsy`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/etloizsy)): controlled four-arm comparison of joint FCOS detection and Dino U-Net thermal Otsu pseudo-mask segmentation ($L_{\text{total}} = L_{\text{FCOS}} + \lambda_{\text{seg}} L_{\text{segmentation}}$) on `ForestPersonsIR train400 / calibration100 / val600` (`256×320`, frozen DINOv3 ViT-S/16, FP32, 10 epochs, batch size `4`, seed `20261211`, identical shared-decoder init SHA `65f536f3...`, protected `test1376` strictly locked and untouched). Implemented clean-room shared-decoder multi-task model (`concat(d8, avg_pool2d(d4, 2))` stride-8 tap guaranteeing non-zero gradients from both heads into all 7 decoder modules) and all 5 joint inference modes in [`src/forestpersons/joint_dino_unet_fcos.py`](src/forestpersons/joint_dino_unet_fcos.py) and [`scripts/run_mr23_joint_dino_unet_fcos.py`](scripts/run_mr23_joint_dino_unet_fcos.py), verifying bit-exact `Arm B == Arm D (λ=0.0)` identity (`max weight diff = 0.00e+00`) and clean gradient balance (`||∇_seg||/||∇_fcos|| = 0.030/0.122/0.201` for `λ ∈ {0.1, 0.5, 1.0}`). **Headline split verdict:** (1) **Standalone `Arm C` (Dino U-Net + Otsu pseudo-mask, `2.92M` params, `23.10 ms/img`) dominated every arm and all 5 joint inference modes** on matched-FP recall, localization, and calibration transfer — the **only** configuration transferring inside both `<=0.30` and `<=0.425` FP/image budgets on `val600` (`R25 0.9867 @ FP25 0.2433`, `R50 0.9600 @ FP50 0.2700`, `P50 0.7805`, `F1 0.8610`, `R75 0.8850`, `AP 0.6866`, `AP25 0.9673`, `AP50 0.9439`, `AP75 0.8278`, `FROC25/50@0.425 0.9950/0.9683`, `R20/R40 0.9765/0.9769`, `small_R50 0.9762`, `1.22 px` center error, `area_ratio50 0.964` with `v20=0.964` confirming zero visible-body box collapse); (2) **Auxiliary pseudo-mask training substantially boosted `fcos_only` at zero inference cost (`21.11 ms/img`)** (`Arm D λ=1.0 fcos_only` vs `Arm A / Arm B`: `AP 0.3066` vs `0.1975 / 0.2056`, `AP50 0.6697` vs `0.5440 / 0.4921`, `AP75 0.2058` vs `0.0801 / 0.1138`, `FROC50@0.425 0.6583` vs `0.5350 / 0.5117`), and Mode 4 `seg_assisted_box_refine` doubled `AP75 → 0.4355` without extra FPs; (3) **Negative multi-task interference degraded `Arm D seg_only`** (`best λ=1.0 AP 0.6017`, `AP75 0.7312`, `FROC50@0.425 0.9333`, `FP50 0.8683`), Mode 3 `seg_assisted_fcos_conf` inflated `val600` FP (`3.05–4.39/img`), and Mode 5 `det_level_fusion` trailed `Arm C` at all FROC budgets (`FP50 2.35–2.55`). Because `Arm D` did not outperform standalone `Arm C`, the conditional gate for immediate joint RGB/full-dataset replacement is **not met** (any future CUDA follow-up should test stop-gradient / two-stage decoder preservation and `train1000+` FCOS schedules). Updated the 51-sheet cumulative workbook `LogXY_Benchmark_20261211_mr23.xlsx`, experiment registry, master roadmap, and HPC execution docs. See the [MR-23 thermal pilot report](docs/reports/mr23_joint_dino_unet_fcos_2026-12-11.md).

Completed **MR-18 Stage 18C** (`2026-12-11`, W&B [`sgaazjj6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/sgaazjj6); prior aborted missing-ZIP-prefix attempt `6qc1p44a`): camera pose error reduction for thermal Airborne Optical Sectioning (Kurmi, Schedl & Bimber 2021, `10.1109/LGRS.2021.3051718`, `arXiv:2012.08606`) and adopted the updated **Search-and-Rescue (SAR) evaluation protocol** (`evaluate_sar_detection_suite` in [`src/forestpersons/evaluation.py`](src/forestpersons/evaluation.py): standard COCO `AP` strictly separated from `AP25`, independent one-to-one matching at `IoU25/50/75`, `FROC@IoU25/50` at `0.15/0.25/0.30/0.35/0.425` FP/image, center localization error, and pred/GT box area ratio), with zero detector retraining and protected `TEST` (`F0–F7, F9, F11`) strictly untouched. Implemented exact sequential GLV-sorted Nelder-Mead pose correction (`kurmi_3dof`, `translation_only`, `rotation_only`, regularized `full_6dof`, gauge-anchored to the frozen reference camera) in [`src/forestpersons/aos_pose_correction.py`](src/forestpersons/aos_pose_correction.py). On `344` synthetic occluded light-field runs (`D ∈ {0, 0.40, 0.65, 0.80}`, 7 error regimes, 2 seeds), exact Kurmi 3-DoF reduced `trans_high` 3D error by `76.7%` (`D=0`, `+15.40 dB` PSNR) and `61.9%` (`D=0.40`, `+8.52 dB`), verified planar `(\Delta t_{xy} \leftrightarrow \Delta\alpha,\Delta\beta)` focus-equivalence (`rot_high` `+17.85 dB` PSNR), and documented heavy-occlusion degradation (`D=0.65–0.80`: `<15%` pose reduction despite `+77–200%` GLV). On `40` real calibrated `TRAIN+VALID` viewpoints (`192` GT people) across `22` controlled arms strictly decoupling aperture radius `R ∈ {2.0, 3.5, 5.5}` from view count `N ∈ {16, 32, 64, 96}` and normalization (`minmax` vs. `p1_p99`), pose correction sharpened every arm (`GLV +5.2–7.8%`, Tenengrad `+65–78%`, `0.39–2.53 s/vp` CPU), unlocked **wide-aperture `P_glv_N96_R55_mm`** as the #1 6-fold fold-averaged LOSO `FROC25@0.425` arm for all three DINOv3-based models (**`DinoUNet 0.913` / `AP25 0.9225` / `VALID/O6 0.955`**, `Frozen 0.253`, `LoRA 0.241` + `#1 FROC50 0.171`), and rescued `Thermal YOLO11s` `5–12×` (`LOSO AP50 0.0196→0.2205`, `FROC25 0.008→0.174`, though single-view `R0` remained `0.273`). **Key negative/nuanced findings:** `0.8–2.0 px` sequential centroid drift reduced strict `AP50`/`AP75` (`DinoUNet` boxes sit at `area_ratio ≈ 0.52`), naive cross-viewpoint pose reuse (`vp0→vp1..4`) failed (`+0.1%` GLV due to anchor gauge mismatch), `p1_p99` hurt MVR after pose correction, and cross-scene threshold transfer remains open. Updated the 49-sheet cumulative workbook `LogXY_Benchmark_20261211_mr18c.xlsx`, master roadmap (`MR-18` & `MR-23` SAR protocol), experiment registry, and evaluation references. See the [MR-18 Stage 18C report](docs/reports/mr18c_aos_pose_correction_2026-12-11.md).

Updated the canonical Master Research Roadmap (`2026-12-11`, planning-only update; zero training executed; protected test splits and existing checkpoints untouched) by adding **`MR-23` — Joint FCOS Detection and Dino U-Net Segmentation with Thermal Pseudo-Mask Supervision** (Priority `6D` / CSV `P5D`, prioritized strictly ahead of deferred alternative detector families in `MR-12`). `MR-23` specifies a controlled four-arm comparison on matched `ForestPersonsIR` `train400 / calibration100 / val600` splits with frozen DINOv3, identical training budgets, and controlled seeds: (1) `DINOv3 + Full-MVR + FCOS`, (2) `DINOv3 + Dino U-Net decoder + FCOS head`, (3) `Dino U-Net + thermal pseudo-mask segmentation`, and (4) `DINOv3 + shared Dino U-Net decoder + joint FCOS and segmentation heads` optimizing `L_total = L_FCOS + lambda_seg * L_segmentation`. Planned analyses cover `lambda_seg` weights, shared decoder feature taps, spatial resolution, calibration-only inference HPO (`<=0.425` and `<=0.30` FP/image), detection–segmentation consistency, and full `AP/AP75/Recall/Precision/FP/FROC/latency/memory/parameter` accounting, with conditional RGB and full-dataset CUDA extension if the thermal pilot is promising. Updated [`docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md`](docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md), [`docs/benchmarks/master_research_roadmap_2026-12-10.csv`](docs/benchmarks/master_research_roadmap_2026-12-10.csv), [`.claude/skills/logxy-cluster/references/hpc-execution.md`](.claude/skills/logxy-cluster/references/hpc-execution.md), [`docs/CLAUDE_CLUSTER_QUICKSTART.md`](docs/CLAUDE_CLUSTER_QUICKSTART.md), and [`docs/GPU_REPRODUCTION.md`](docs/GPU_REPRODUCTION.md).

Completed **MR-18 Stage 18B** (`2026-12-11`, W&B [`cyd8akux`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/cyd8akux); prior aborted attempt `zolgr0wy`): AOS automatic visibility optimization (Kurmi, Schedl & Bimber 2020 `10.1109/LGRS.2020.2987471` GLV & 2021 `10.1109/LGRS.2021.3051718` `N·Var[X]`) and downstream 4-detector evaluation with zero retraining and protected `TEST` (`F0–F7, F9, F11`) strictly untouched. Audited `JKU-ICG/AOS` and confirmed its `F0` demo (`20191004_091652.tiff`) corresponds to protected `TEST/F0` (excluded via hard split guard) and that `LFR_SIMPLE` is Linux/OpenGL/non-commercial; implemented a clean-room portable PyTorch planar AOS renderer + `Grid + SLSQP` GLV optimizer in [`src/forestpersons/aos_visibility.py`](src/forestpersons/aos_visibility.py). On controlled synthetic 3D occluded light fields (`D = 0..0.80`), GLV recovered exact tilted ground planes at `80%` volumetric occlusion (`|Δd|=0.08`, `|Δtx|=0.19°`, `|Δty|=1.82°`) while Laplacian variance failed (`12°` tilt error) and Tenengrad degraded (`5.4°`). On **40 real calibrated `TRAIN+VALID` viewpoints** (`8` scenes `O1–O6/F8/F10 × 5`, `192` GT people; verified `1:1` `0.00 px` / `NCC 0.9994–0.9999` label identity between `RAW_lowresRGB` TIFFs and `YOLO.zip`), automatic GLV optimization (`B` vs. fixed COLMAP `A` at `N=64, R_ap=3.5`) doubled DINOv3 Full-MVR 6-fold LOSO `AP` (`Frozen 0.0511→0.1000`, `AP75 2.57×`, `FROC50 6.5×`; `LoRA 0.0634→0.1318`, `AP75 2.89×`, `FROC50 8.5×`), and calibration-selected `C_det_opt` `B2 (GLV N=32)` reached LOSO `AP 0.1224 / 0.1422` (global `0.0819 / 0.0904`, beating single-view `R0` `0.0715 / 0.0769`). **Key negative/nuanced findings:** pure `minmax` GLV hurt `DinoUNetInspired (16C.7)` (`LOSO AP 0.0904→0.0633`, `r(GLV, AP) = -0.25`) until paired with `p1_p99` contrast (`C_det_opt B4` jumped to `LOSO AP 0.1288`, `R 0.6513`, global `AP 0.1085`); `Thermal YOLO11s` remained collapsed (`AP 0.001–0.005`); `N·Var[X]` favored wide `N=96` (suboptimal for MVR due to residual pose blur); and `Grid+SLSQP` cost `~20.3 s/vp`. Updated the 47-sheet cumulative workbook `LogXY_Benchmark_20261211_mr18b.xlsx`. See the [MR-18 Stage 18B report](docs/reports/mr18b_aos_visibility_optimization_2026-12-11.md).

Completed **MR-03 Stage W0** (`2026-12-11`, W&B [`3wt0ga3q`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/3wt0ga3q); prior failed table-type attempt `6e2bwj4y`): official `971.6 MiB` single-flight `WiSARD_Multi_Modal_Sample.zip` audit (`210417_MtErie_Enterprise`; MD5 `4e0c4a86...`, SHA-256 `fd9bd786...`, CRC OK, read directly via `zipfile.ZipFile` with zero duplicate extraction; full `40.54 GB` `WiSARDv1` NOT downloaded; zero training). Audited `264` VIS `3840×2160` (`16:9`, `1,022` boxes, `0%` small native / `100%` small at `640w`) + `264` IR `640×512` (`5:4`, `R==G==B` exact grayscale JPEG, `100%` white-hot `+42.1`, `1,006` boxes, `98.8%` COCO-small med `13.0×22.8 px`), with `0` malformed/OOB labels, `0` exact duplicates, `0` EXIF/YAML/calibration/license files, and strong intra-flight temporal correlation (adjacent `dHash` median `1.0/64`, `174/263` IR `<=4`, proving flight-disjoint splitting is mandatory). Caught a critical **0-based VIS (`0..263`) vs. 1-based IR (`1..264`)** `lag = -1` indexing offset (`264/264` pairs, `3/3` empty-frame matches `VIS 202–204 ↔ IR 203–205`). Across `1,005` matched person annotations, raw same-coordinate normalized box IoU was **`0.0000` median** (`0.0461` mean, `78.1%` zero overlap, `22.08 IR px` / `121.4 VIS px` median shift, `1.500×` width / `1.100×` height FoV mismatch), and drone motion speed correlated with oracle static-rig affine residual at **Pearson `r = 0.9252`** (`med cos = -0.996`, `p95 = 39.24 IR px`, up to `66.2 px` vs. `2.03 px` hovering), proving a `~0.45`-frame temporal sync jitter. On `17` stratified pairs (`68` persons), **`0 / 6`** strictly label-free registration methods passed the `8 px med / 16 px p95` gate (all 5 `rgbt_registration.py` methods scored `0.0000` med IoU; our label-free multi-scale NMI+Edge probe reached `3.76 IR px` med / `0.5582` med IoU / `67.7%` `IoU≥0.50` but failed `p95 = 34.51 px` at `18.8 s/pair`). Validated `rgb_thermal_feasibility` verdict: `verified_paired_unregistered` (`supports_coordinate_level_fusion == False`), keeping pixel-level and feature-level fusion **BLOCKED** and confirming WiSARD lacks AOS single+integral geometry. Updated the 45-sheet cumulative workbook `LogXY_Benchmark_20261211_mr03_w0.xlsx` and prepared the full `WiSARDv1` flight-disjoint `50/15/15/20` protocol in [`src/forestpersons/wisard.py`](src/forestpersons/wisard.py). See the [MR-03 Stage W0 report](docs/reports/mr03_wisard_stage_w0_sample_audit_2026-12-11.md).

Completed **MR-08 / MR-17 Stage 1** (`2026-12-11`, W&B [`ok4uq5oa`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ok4uq5oa)): AOS Single vs. Integral thermal detection and Single + Integral Fusion (`Zenodo 4024677/YOLO.zip` `7.96 GB` MD5 `f803a9af...`, `Zenodo 10450971/Code.zip` `18.84 MB` MD5 `dc1c85ec...`, `Zenodo 10210035/Data.zip` `7.87 MB` MD5 `943033b6...`; zero retraining; protected `TEST` split strictly untouched). Reproduced Youssef & Bimber (2024) exact 3-channel VGG19 + Tikhonov saliency fusion in [`src/forestpersons/aos_fusion.py`](src/forestpersons/aos_fusion.py) on MPS (`197.4 ms/img`) and CPU (`483.7 ms/img`) at `SSIM 0.93–0.99` on Demos `1/3/5/6` (documenting Demo 2's non-additive saved reference). Audited `SARAOS/img` vs. `SARAOS/AOS` geometry: raw frames are unaligned (`med IoU 0.037–0.167`), while label-free FFT phase cross-correlation (`9.35 ms/frame` across `3,079` `rot000` frames) aligned **80 matched `TRAIN+VALID` pairs** (`60` positive `O1–O6` at `med IoU 0.757–0.920` / `0.98–3.46 px` + `20` empty `F8`/`F10`), keeping published YOLOv3-SPP `TEST`-only `IoU=0.25` JSONs strictly separated. Across all 4 SHA-256-verified source-locked thermal detectors, adapted thermal Bimber fusion (`72.6 ms/img`) decisively beat `B_integral` and naive `0.5/0.5` `C_simple` on all 3 box detectors (`Frozen AP 0.1167→0.2102`, `AP75 1.94×`, `+61` net TPs, `5/6+`; `LoRA AP 0.1498→0.2493`, `AP75 1.90×`, `R 0.3923→0.6196`, `+95` net TPs; `YOLO11s 0→158` TPs, `AP 0.0005→0.0512`, `6/6+`), confirmed on the `SingleGT` sensitivity check. **Key negative/mixed findings:** on `LoRA` (strongest model), `A_single` still led `AP75` (`0.1039` vs. `0.0929`), `FROC50@0.425` (`0.4057` vs. `0.2273`), and 6-fold scene-disjoint LOSO (`R 0.300 @ FP 0.433` vs. `0.197 @ FP 0.450`) due to additive background clutter; `DinoUNetInspired (16C.7)` preferred pure `B_integral` (`AP 0.0503` vs. `0.0382`, `-18` net TPs, `0/6` LOSO folds); and `O1–O6` are open-canopy winter flights unlike locked dense-foliage `TEST`. Updated the 43-sheet cumulative workbook `LogXY_Benchmark_20261211_mr08_mr17.xlsx`. See the [MR-08 / MR-17 report](docs/reports/mr08_mr17_aos_single_integral_fusion_2026-12-11.md).

Completed **MR-18 Stage 18A** (`2026-12-11`, W&B [`2kqnb1f6`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2kqnb1f6)): AOS optical/geometric image-formation sensitivity analysis on already-local `Zenodo 6382373` `SARAOS_thermal/AOS/{TRAIN,VALID}` (**574 unique images** across Slice A `432`-image exact balanced `3×3×3×2` optical factorial + Slice B `158`-image rotation sweep; **`TEST` split strictly untouched**; zero downloads, retraining, or target tuning). Evaluated all 4 SHA-256-verified source-locked thermal detectors: on Slice A (`2,268` GTs + `108` empty frames), `Thermal LoRA Full-MVR` led ranked `AP` (`0.0710`, `AP50 0.2645`, `R 0.2690`, `FP 1.488`, empty `FP 0.287`), `Thermal Frozen Full-MVR` reached `AP 0.0539 / R 0.2024 / FP 1.317`, `DinoUNetInspired (16C.7)` achieved highest `AP50` (`0.2952`), `Recall` (`0.5573`), COCO-small recall (`0.522`), and speed (`25.5 ms/img`) with high cross-domain `FP/img` (`4.157`; `5.296` on empty `F8`/`F10`), and `Thermal YOLO11s` collapsed zero-shot (`AP 0.0001`, `FP 5.880`). `conAHE` was the strongest factor with opposite model effects (`DinoUNet AP 0.0392→0.1136 [2.90×]` and `FROC50 0.0758→0.2998` across `5/6+` scenes, but `+3.778` empty FP/img; degraded `Frozen/LoRA` AP and drove `YOLO11s` FP `0.75→11.01`). Perturbing `fpH` away from `0.00 m` reduced `Frozen`/`LoRA` AP on **`6/6` positive scenes** (composite defocus `0→3` cut LoRA AP `-30.5%`), while `DinoUNetInspired` was defocus-invariant. Direct component-area auditing proved **`0 / 1,264` (`0.0%`)** `DinoUNetInspired` TPs were suppressed by `min_area=64` on AOS (`min` TP area `83 px` at `256×320`; `102` FPs removed). Updated the 41-sheet cumulative workbook `LogXY_Benchmark_20261211_mr18a.xlsx`. See the [MR-18 Stage 18A report](docs/reports/mr18a_aos_image_formation_sensitivity_2026-12-11.md).

Phase 16C.7 (`MR-02`) completed calibration-only inference hyperparameter optimization for `DinoUNetInspired` on `ForestPersonsIR` (`calibration100 → val600`; zero retraining; protected `test1376` untouched; W&B [`2nh0877g`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/2nh0877g)). Reusing the SHA-256-verified Phase 16C.6 checkpoints (`2fede9b9...`, `4810e363...`) and cached FP32 `256×320` probability maps reproduced Phase 16C.6 within `1e-4`. A prespecified deterministic `calibration100` grid search (`108` post-processing configs × `22` score thresholds per arm) converged under both `<=0.425` and conservative `<=0.30` calibration budgets to `(mask_thr=0.30, min_area=64, score_agg=p90, score_thr=0.99)` for `thermal_pseudo_mask`, cutting `val600` FP/image by **`88.93%`** (`2.7700 → 0.3067`, `-1,478` FPs; passes `<=0.425`, misses `0.30` by `0.0067`) with **`0` lost true positives** (`Recall 0.9550`, `IoU75 Recall 0.8733`, `R20 0.9718`, `R40 0.9703`, `Precision 0.7569`, `F1 0.8445`, unthresholded ranked `AP 0.6673`, `AP75 0.7938`, `AR@100 0.7585`, descriptive `FROC IoU75@0.425 0.8733`, `24.1 ms/image`, `1208 MiB` MPS). For `box_mask`, `(0.80, 64, mean, 0.97)` cut FP/image `1.0267 → 0.2233` (`-78.25%`) while raising `AP75` `0.3449 → 0.3971` and `Recall` `0.9783 → 0.9817`. Because `seq 052` still produces `0.695` FP/image (`pseudo`), `min_area=64`/`score_thr=0.99` sit at the grid upper boundary (risking tiny-target suppression on high-altitude datasets), and `cal100`/`val600` were historically exposed in Phase 16C.6, the detector remains a development diagnostic pending multi-sequence calibration (`MR-10`) and single locked `test1376` verification. See the [Phase 16C.7 calibration report](docs/reports/phase16c7_dino_unet_calibration_2026-12-11.md).

Completed the comprehensive Oliver Bimber publication portfolio screening and AOS research roadmap extension on 2026-12-10 (read-only literature, code, and dataset audit; zero training, inference, or large downloads executed). Retrieved 455 raw records across Semantic Scholar (220), Crossref (176), `JKU-ICG/AOS` (29), arXiv (25), and ORCID (5) — reporting honestly that Google Scholar, DBLP (anti-bot challenge), and OpenAlex `/works` (HTTP 401) were not bypassed — and deduplicated to **205 unique verified publications** (`12` Class A, `10` Class B, `7` Class C, `14` Class D, `162` Class E; `27/27` mandatory candidates verified). Added [`docs/research/bimber_publication_screening.csv`](docs/research/bimber_publication_screening.csv), [`docs/research/bimber_relevant_publications.md`](docs/research/bimber_relevant_publications.md), [`docs/research/bimber_literature_to_experiment_matrix.csv`](docs/research/bimber_literature_to_experiment_matrix.csv), and [`docs/planning/AOS_RESEARCH_EXTENSION_2026-12-10.md`](docs/planning/AOS_RESEARCH_EXTENSION_2026-12-10.md); extended [`docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md`](docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md) and [`docs/benchmarks/master_research_roadmap_2026-12-10.csv`](docs/benchmarks/master_research_roadmap_2026-12-10.csv) with `MR-17`–`MR-22` while preserving `MR-00`–`MR-16`; verified partial AOS blocker relief (`Zenodo 4024677/YOLO.zip` single-view thermal labels, `JKU-ICG/AOS` Flight `F0` DEM + `LFR_SIMPLE`, `Zenodo 6382373` focal-plane filenames); fixed the WiSARD citation (`10.1109/IROS47612.2022.9981298`, `arXiv:2309.04453`); and updated Claude skill references.

Published the canonical December 10 Master Research Roadmap ([`docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md`](docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md) and [`docs/benchmarks/master_research_roadmap_2026-12-10.csv`](docs/benchmarks/master_research_roadmap_2026-12-10.csv)), preserving the December 9 roadmap as historical evidence and integrating all December 10 supervisor instructions (MALA HPO investigation, WiSARD visual–thermal dataset, Oliver Bimber / AOS literature and Zenodo `4024677`/`6382373` geometry blockers) alongside full-dataset HPC workflows. Completed read-only audits in [`docs/reports/mala_hyperopt_feasibility_audit_2026-12-10.md`](docs/reports/mala_hyperopt_feasibility_audit_2026-12-10.md) (recommending native Optuna + deterministic grid search for CV HPO while keeping MALA isolated in a conditional track), [`docs/reports/wisard_and_aos_literature_audit_2026-12-10.md`](docs/reports/wisard_and_aos_literature_audit_2026-12-10.md), and [`docs/CHECKPOINT_TRANSFER_INVENTORY.md`](docs/CHECKPOINT_TRANSFER_INVENTORY.md) (exact byte sizes and SHA-256s for 11 reference/pilot checkpoints + 1 interrupted clean-B400 LoRA resume candidate, `201.49 MiB` total). Extended the `.claude/skills/logxy-cluster` skill and quick-start guide with HPO/MALA, WiSARD, AOS, and full architecture coverage, and specified Phase 16C.7 (`DinoUNetInspired` thermal pseudo-mask calibration-only inference optimization) as the immediate next experiment. No new training, downloads, or cluster jobs were executed.

Completed the Claude Code Agent Skill and external HPC cluster handover on 2026-12-10 without running new model training, dataset downloads, or cluster job submissions. Added repository-native [`CLAUDE.md`](CLAUDE.md), [`.claude/skills/logxy-cluster/SKILL.md`](.claude/skills/logxy-cluster/SKILL.md) with 8 on-demand operational references covering both historical subset reproduction and full official dataset workflows, configurable SLURM and scheduler-agnostic HPC job templates under [`configs/hpc/`](configs/hpc/README.md), and the external researcher quick-start guide [`docs/CLAUDE_CLUSTER_QUICKSTART.md`](docs/CLAUDE_CLUSTER_QUICKSTART.md). Applied backward-compatible portable-path and CUDA-compatibility fixes across Phase 16C.4/16C.5/16C.6, POP evaluation, feature caching, and thermal YOLO scripts; extended `scripts/infer_logxy.py` with `dino_unet`, optional `2x2`/`full+2x2` SAHI tiling, visualization, timing, and W&B tracking; added reusable full-dataset `scripts/train_dino_unet.py` (RGB box-mask and thermal pseudo-mask) and `scripts/prepare_full_dataset_manifests.py`; and updated [`configs/checkpoints.json`](configs/checkpoints.json) (`tier: core` 7 preserved + `tier: extended` 4 verified + 1 interrupted resume candidate). Real NVIDIA CUDA execution and Claude Code runtime skill discovery remain unverified locally pending external cluster access.

Phase 16C.6 completed a matched causal mask-supervision pilot for `DinoUNetInspired` (frozen DINOv3 ViT-S/16 + SpatialPriorPyramid + FAPM + U-Net decoder, `256×320`, 10 epochs, `ForestPersonsIR train400 → calibration100 → val600`; `test1376` untouched; W&B [`ldycbl9d`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/ldycbl9d)). Replacing solid rectangular box masks (`fill=1.00`) with deterministic box-constrained Otsu thermal silhouette pseudo-masks (`fill=0.409`) raised `pycocotools`-verified `AP` **`0.4610→0.6809`** (`+0.2199`), **`AP75` `0.3449→0.8119`** (`+0.4670`, `2.35×`), `AR@100` `0.5365→0.7585`, and descriptive FROC `IoU≥0.75` recall at `0.425` FP/image `0.4917→0.8667` at `24.0 ms/image` (`~41.7 FPS`), closing the thermal `train400` localization gap to `Thermal YOLO11s` (`AP 0.6986 / AP75 0.8352`). Transferred `calibration100` operating FP/image remained high (`2.77` at `mask_thr=0.30`), requiring stricter mask-threshold/area calibration before locked testing. See the [Dino U-Net thermal pseudo-mask report](docs/reports/phase16c6_dino_unet_thermal_2026-12-10.md).

Phase 16C.5 completed the thermal high-altitude stride-16 scale-limit test (`2×2` overlapping SAHI tiling on `POP calibration200 → development200`; zero training; `protected_test900` untouched; W&B [`q16xsaps`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/q16xsaps)). Without weight changes, `full_plus_tiled_2x2` raised strict zero-shot Frozen AP **3.19×** (`0.0498→0.1591`), AP75 **5.96×** (`0.0162→0.0967`), and IoU50 coverage `34.3%→80.1%`; on Mixed 1:1 replay it raised AP `0.2497→0.2791`, AP75 `0.1477→0.1990` (`+34.7%`), tiny `<32px` IoU50 coverage `61.3%→96.8%`, and tiny IoU75 coverage `3.2%→32.3%` while cutting cal-locked FP/image `0.645→0.455` at `5×` latency (`1.28 s/img`). See the [thermal SAHI report](docs/reports/phase16c5_thermal_sahi_pop_2026-12-10.md).

Phase 16C.4 completed label-free unsupervised threshold adaptation across 10 saved-prediction shift cases (`ForestPersonsIR test1376`, `RGB eval200`, `POP test900`, `AIResQ 1988`; W&B [`w5upei8m`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/w5upei8m)). Alert-rate matching restored both RGB `eval200` regimes into the `<=0.425` FP/image budget (`0.560→0.370` and `0.605→0.415`) while increasing F1 (`+0.0292/+0.0177`), but failed under target-prevalence shift (`IR Seq 056` ~2.0 alerts/image vs lower-density targets). See the [unsupervised calibration report](docs/reports/phase16c4_unsupervised_calibration_2026-12-10.md).

Phase 16C.3 completed capacity-matched DINOv3 block-9 + block-12 feature fusion on clean-B400 (`block9` / `blocks9_12` / `full_mvr`, `923,622` trainable params each, locked `calibration200 → val600`). `blocks9_12` did not improve over `block9` (`AP 0.1836` vs `0.2061`, `AP75 0.0589` vs `0.0729`, `ΔAP50 −0.0441 [−0.0832, −0.0023]`) or `full_mvr` (`AP 0.2015`, `AP75 0.0607`); learned layer weighting is retired per the Phase 16C stop condition. Online W&B evaluation run [`m9ang9ev`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/m9ang9ev). See the [block-9+12 fusion report](docs/reports/phase16c3_block9_12_fusion_2026-12-10.md).

Phase 16C.2 completed on all 1,988 AIResQ images. At locked source thresholds YOLO found 76/2,643 people, Frozen 20 and LoRA 20. All exceeded 0.425 FP/image. See the [thermal transfer report](docs/reports/phase16c2_airesq_locked_transfer_2026-12-10.md).

## Completed

- Phase 16C.1 completed 10,000 paired folder resamples. YOLO11s exceeded Frozen MVR by 0.3506 AP75 (simultaneous interval 0.2717–0.4207). See [paired statistical validation](docs/reports/phase16c1_paired_statistical_validation_2026-12-09.md).

- Completed Phase 16C.0 research-gap audit on 2026-12-09 without model
  training, inference, downloads or checkpoint changes. The audit reconciled
  187 registry rows, the original internship workplan, completed localization,
  detector, cross-dataset, temporal and representation studies, prepared CUDA
  workflows and primary literature through the audit date. It retires repeated
  FCOS loss/assignment/NMS/scaling, generic box-refinement, U-Net/FPN/stride-8,
  anomaly-proposal and action-free temporal variants from the immediate plan.
- The first proposed experiment is canonical saved-prediction statistical
  validation: paired released-folder bootstrap and FROC for matched
  YOLO/Frozen/LoRA holdout1200 predictions at fixed FP budgets. No new model
  compute is required, and the historically exposed holdout plus proxy nature
  of folder grouping must remain explicit. The next evidence priorities are a
  locked AIResQ thermal transfer benchmark, clean-B400 LoRA completion on
  external CUDA, one capacity-matched block9+12 feature pilot and conditional
  DEIMv2-L ViT-S training after license/weight/CUDA gates. See
  `docs/reports/phase16c0_research_gap_audit_2026-12-09.md`,
  `docs/benchmarks/phase16c0_remaining_experiments_2026-12-09.csv` and
  `docs/planning/PHASE16C_RESEARCH_ROADMAP_2026-12-09.md`.

- Prepared the repository for external CUDA reproduction on 2026-12-09 without
  changing historical models, metrics, splits or experiment status. A local
  annotated recovery tag `pre-cuda-repro-20261209` points to pre-change commit
  `5c54ee8`. Canonical Frozen/LoRA train and RGB/thermal evaluation entry points
  now support strict `auto|cpu|mps|cuda|cuda:N` selection with CUDA preferred;
  explicit unavailable devices no longer silently fall back. FP32 remains the
  historical default and real CUDA execution is pending external verification.
- Added portable path/config/runtime helpers, environment/dataset/checkpoint
  validation, RGB/thermal single-image or folder inference, selected checkpoint
  SHA manifest, platform-separated requirements, GPU-limited examples, CPU CI
  and focused portability tests. W&B local evidence now has a repository-
  relative default while entity/project/server remain externally configurable.
- Rewrote the root README and added installation, architecture, dataset,
  checkpoint, training, evaluation, GPU reproduction, experiment index,
  repository map and troubleshooting guides. Historical personal paths remain
  only in preserved provenance/configuration artifacts and are documented, not
  used by portable defaults. Local and clean-clone validation both passed 670
  tests with three skips, Python compilation, config checks and maintained CLI
  help checks. See
  `docs/reports/github_cuda_reproducibility_preparation_2026-12-09.md`.

- Completed Phase 16B DINO-WM audit and bounded action-free temporal feature
  prediction on 2026-12-08. The original action-conditioned DINO-WM is not
  reproducible with local data because no candidate dataset provides drone
  actions/proprioception. AOS raw thermal supplies timestamped flights, camera
  poses and the official 7/1/10 scene split, so Branch B used 84/24/37
  non-overlapping context3→future1 windows with 1–2 s verified gaps and zero
  partition overlap. Frozen DINOv3 grids were 16×16×384; the causal predictor
  had 173,856 trainable parameters.
- On official AOS test scenes, persistence/history-average/learned-predictor
  MSE was .0005902/.0004862/.0012757 and cosine similarity was
  .8867/.9067/.7551. The learned predictor was worse than both references and
  below history averaging in all ten scenes despite decreasing training loss.
  Raw AOS frames lack person boxes/tracks, so AP, recall, visibility,
  localization and FP/image were not computed or inferred. Online W&B smoke
  `bzx0c0h3` and primary `vjbg3zj2` completed; the primary has five aggregate
  tables and four native charts with no media/model/data upload. See
  `docs/reports/phase16b_dino_wm_2026-12-08.md`.
- The refreshed local evidence export is
  `/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261208T225440Z/`:
  310 catalogued W&B runs, 100 finished accepted primaries, 145
  registry-referenced run IDs, 323 normalized benchmark rows and a verified
  26-sheet workbook with a dedicated `DINO-WM` sheet.

- Completed Phase 16A.17 comprehensive saved-prediction error decomposition on
  2026-12-08 with no training or new model inference. Seven model/protocol
  pairs were analyzed. On matched holdout1200, YOLO/Frozen/LoRA post-NMS
  IoU>=0.75 coverage was 1012/657/648 of 1461 GT; AP75 was
  .6247/.2741/.2657. Frozen covered 1356 GT at IoU>=0.50, showing that the
  dominant YOLO gap is accurate box localization rather than total proposal
  absence. GT-informed background/duplicate removal changed Frozen AP75 only
  .2741→.2795 and cannot close the gap.
- Preserved raw Frozen/LoRA candidates attribute final misses to NMS
  115/117, top-k 40/35, threshold 34/24 and localization 33/38. V20 post-NMS
  IoU75 coverage was 137/79/83 for YOLO/Frozen/LoRA. The RGB U-Net decoder
  reduced IoU50/75 coverage 702/316→682/262 and increased missed GT 131→230.
  POP adaptation improved coverage but tiny recall remained .035; mixed replay
  mitigated source forgetting without solving tiny-person detection.
- The Phase 16A.14 AUROC audit found its .9684–.9989 headline depends on
  candidate pools with .727–.987 FP prevalence and score-ranked matching.
  Fresh score-independent geometry labels produced .867–.953 AUROC on the
  selected RGB artifacts; this remains a diagnostic, not a deployable recovery
  method. ForestBelongings silver-label filters remain unsupported by protected
  evaluation gains.
- Definitive W&B aggregate `mezj9z6y` contains 12 native tables and 12 native
  charts with aggregate metrics only. The 16A.15→16A.16 tracking change was
  296→306 catalogued runs and 95→98 finished accepted primaries, not 95→177.
  The earlier 171→177 values were registry token counts contaminated by date
  strings. The corrected Phase 16A.17 export contains 308 catalogued runs, 99
  finished accepted primaries, 143 registry-referenced run IDs and 317
  normalized rows. See
  `docs/reports/phase16a17_error_decomposition_2026-12-08.md`.

- Completed bounded Phase 16A.16 few-shot/label-efficiency completion on
  2026-12-08. A protected-partition-clean train400 manifest contains 400
  images/528 people, SHA-256 `e67d9d59...a5e`, and zero overlap with every
  named calibration/evaluation manifest. Historical Phase 13 rows remain
  historical because their nested subsets overlap newly protected images.
- On calibration200-locked val600, clean-B400 Frozen Full-MVR reached AP
  0.2088, AP75 0.0633, AR@100 0.3494, recall 0.6182, R20 0.3103, R40 0.5588
  and 0.3967 FP/image. YOLO11s reached AP 0.4171, AP75 0.3829, AR@100 0.5490,
  recall 0.7984, R20 0.6092 and R40 0.7412, but its calibration-selected
  threshold transferred from 0.4250 to 0.4317 FP/image and was not retuned.
  Frozen/YOLO post-NMS IoU>=0.75 GT coverage was 0.2069/0.5314.
- The matched LoRA B400 arm completed six of 20 epochs (600/2,000 optimizer
  steps), then was deliberately interrupted for resource safety at 12.76 GB
  peak MPS driver allocation and near-exhausted swap. Its W&B run `3xlzs789`
  is preserved but not evaluated as a final benchmark. Completed train/eval
  runs are `bn57l3yr`/`r860njgn` (Frozen) and `q3y7yock`/`2dx16zri` (YOLO);
  aggregate `77ej5kn1` has seven tables and 13 native charts. See
  `docs/reports/phase16a16_few_shot_completion_20261208.md`.
- The refreshed cumulative export is
  `/Users/canberk/Desktop/LogXY/experiment_tracking/exports/20261208T161942Z/`:
  306 catalogued W&B runs, 177 registry-accepted primary runs, 310 normalized
  benchmark rows, zero metric discrepancies and a verified 24-sheet workbook
  with a dedicated `Few Shot Completion` sheet.
- Phase 16A.16 focused validation passed 23 tests; the maintained repository
  suite passed 648 tests with three skips. Unbounded root collection remains
  unsupported because preserved third-party/legacy smoke tests require optional
  `tensorboard` or `ultralytics` in a different environment.

- Completed Phase 16A.15 scene-disjoint evaluation on 2026-12-07 with two
  fresh, initialization-matched Frozen DINOv3 ViT-S/16 + Full-MVR + shared
  FCOS heads. Both arms used 400 images, 445 persons, 20 epochs, 8,000 optimizer
  steps and seed 20261207. The image-disjoint diagnostic shared 40/40 released
  sequence folders with locked evaluation200; the primary arm had zero folder
  overlap. Calibration100 was group-isolated from both training arms and the
  evaluation. Exact SHA duplicate and dHash near-duplicate screens found zero
  candidates among the selected scope.
- On the same 200 images/219 GT, image-disjoint versus scene-disjoint reached
  AP .2276/.1453, AP75 .1100/.0491, AR@100 .3959/.3110, recall .6256/.5251,
  R20 .3594/.2188, R40 .5797/.6232 and FP/image .560/.605. The paired
  group-bootstrap recall gap was −.1011 with 95% interval [−.1818, −.0258].
  Raw IoU75 coverage fell 131→100 and post-NMS IoU75 coverage 59→42. Both
  calibration-selected thresholds failed FP-budget transfer on evaluation.
- W&B runs are `r83w7j5y`, `0zcyqu5a`, `u2xn00ip`, and aggregate `cv2v60h4`
  (ten native tables, nine charts; no dataset/model/prediction media uploaded).
  The refreshed cumulative export has 296 W&B runs, 95 finished accepted
  primary runs, 307 normalized benchmark rows, zero discrepancies and a
  verified 23-sheet workbook with a dedicated `Scene Disjoint` sheet.
  The released folder is not asserted to be a physical scene, flight or person
  identity; all images were historically available within train5000. See
  `docs/reports/phase16a15_scene_disjoint_evaluation_2026-12-07.md`.

- Completed Phase 16A.14 post-hoc uncertainty estimation on 2026-12-07 using
  preserved Phase 16A.1/16A.2 per-view predictions; no model training,
  inference, checkpoint or architecture changes occurred. RGB used
  calibration200/val600 and thermal used calibration100/val600. Protected
  holdout/test and ForestBelongings review labels were not accessed.
- Confidence was the strongest general false-positive ranker (FP AUROC
  0.9684–0.9989). TTA box disagreement supplied complementary localization
  signal, raising localization-error AUROC from 0.7013 to 0.7080 for RGB
  Frozen, 0.7784 to 0.7924 for RGB YOLO, 0.5508 to 0.6054 for thermal Frozen,
  and 0.5720 to 0.6366 for thermal LoRA. TTA score and Frozen–LoRA disagreement
  were weaker FP rankers. An unweighted combined score failed the calibration
  AURC gate for all six models and was not deployed.
- Calibration-locked confidence filtering brought RGB Frozen from 0.4933 to
  0.4050 FP/image while losing 11 TP and lowering R20 0.6667 to 0.6207. It
  removed 50 thermal LoRA FP with zero TP loss (0.3650 to 0.2817 FP/image).
  RGB LoRA and thermal YOLO still exceeded 0.425 on val600, demonstrating
  threshold-transfer failure. RGB YOLO TTA-box filtering removed 27 FP with
  no TP loss, but requires multi-pass inference. Prediction uncertainty cannot
  recover the 45/47 RGB Frozen/LoRA GT with no IoU50 candidate.
- Phase 16A.12 corruption reuse found weak pooled association between mean
  confidence uncertainty and AP loss (Pearson r=0.2931); it is not a reliable
  universal shift alarm. Final tie-safe accepted W&B runs are `ac37ued2`,
  `lsxlv1vs`, and aggregate `s2p8qujj` (nine native tables and nine charts; no raw predictions,
  images, datasets or checkpoints uploaded). The new cumulative workbook
  records 290 W&B runs and 305 normalized rows with zero discrepancies while
  preserving the Phase 16A.13 snapshot. See
  `docs/reports/phase16a14_uncertainty_estimation_2026-12-07.md`.

- Completed Phase 16A.13 DINOv3 feature-representation ablation on 2026-12-04
  using existing cached blocks 3/6/9/12. Five capacity-matched heads (923,622
  trainable parameters each) compared individual blocks against Full MVR.
  RGB used the nested train400 control for 20 epochs with calibration200-only
  threshold selection and val600 evaluation. Thermal used matched RGB
  initialization followed by two epochs on ForestPersonsIR train400, with
  calibration100-only threshold selection and thermal val600 evaluation.
- RGB block 9 was strongest: AP 0.2163, AP75 0.0732, AR@100 0.3575, recall
  0.6115, R20 0.3448, R40 0.5647 and FP/image 0.3667. Full MVR retained
  slightly higher raw IoU>=0.75 coverage (0.5527 versus 0.5367), but block 9
  produced higher post-NMS IoU>=0.75 coverage (0.2256 versus 0.2163) and 98
  block9-only GT versus 46 Full-MVR-only GT.
- Thermal block 9 was strongest by AP/AP75/AR and localization coverage
  (0.3737/0.1899/0.4965; raw/post-NMS IoU75 0.7283/0.4383), but its
  calibration-selected operating point transferred to 0.4783 FP/image on
  val600. Full MVR reached the highest recall (0.9533) but also overshot at
  0.4817 FP/image. Block 12 was the strongest budget-compliant arm at AP
  0.2810, AP75 0.1223 and FP/image 0.4150. Pairwise 3+6, 9+12 and learnable
  layer weighting remain unexecuted rather than inferred.
- Evenly sampled feature diagnostics found block 9 had the highest channel
  variance and strongest person/background-proxy centroid separation in both
  modalities. These are descriptive diagnostics; patches outside annotated
  person boxes are not verified vegetation. Accepted aggregate W&B run
  `jwksl265` contains scalar tables and native charts only. No datasets,
  images, annotations, predictions, caches or checkpoints were uploaded. See
  `docs/reports/phase16a13_feature_representation_ablation_2026-12-04.md`.

- Completed Phase 16A.12 controlled environmental-robustness evaluation on
  2026-12-03 without retraining or changing canonical checkpoints. The bounded
  primary matrix streamed one predeclared severity for Gaussian blur, motion
  blur, additive noise, 0.50 resolution loss, JPEG40 and contrast/brightness
  over ForestPersons RGB val600 and ForestPersonsIR thermal val600; RGB also
  included bounded synthetic haze. Primary metrics use unchanged clean-domain
  thresholds, with independently corrupted calibration splits reported
  separately. Synthetic transformations are stress tests, not physical sensor
  or atmospheric models.
- Across the six matched corruptions, RGB YOLO/Frozen mean AP retention was
  0.9841/1.0022 and AP75 retention 0.9690/1.0564; the latter reflects Frozen's
  low clean AP75 rather than superiority. RGB YOLO synthetic haze was the
  largest loss (AP 0.5547→0.4658, AP75 0.5751→0.4566, R20
  0.7989→0.6437). RGB Frozen remained above the 0.425 val FP budget on clean
  and every corruption.
- Thermal YOLO/Frozen mean AP retention was 0.9843/0.9775 and AP75 retention
  0.9866/0.9309. Thermal Frozen was most sensitive to noise: AP75
  0.5622→0.4331, post-NMS IoU75 coverage 0.7367→0.6450 and FP/image
  0.2250→0.3717. Thermal YOLO retained AP75 0.9169–0.9454 across the bounded
  corruptions, although its clean and JPEG fixed-threshold FP rates exceeded
  0.425. Raw candidate diagnostics are available only for DINOv3; YOLO's
  adapter exposes post-NMS outputs.
- Accepted W&B runs are `o0bz7enq`, `lzmfboxl`, `vbl78i99`, `9mchhe8e`, and
  aggregate `y1mcipjb` (seven native tables, 16 charts; no media/model/data
  uploads). Additional severities, LoRA matrices, protected tests and optional
  corruption-aware training remain unexecuted. See
  `docs/reports/phase16a12_environmental_robustness_2026-12-03.md`.

- Completed Phase 16A.11 thermal preprocessing on 2026-12-02 without changing
  frozen DINOv3 ViT-S/16 + Full-MVR + FCOS. Training-side audits confirmed
  that ForestPersonsIR and POP are rendered 8-bit equal-channel grayscale,
  not radiometric temperature. Six deterministic methods were screened on
  ForestPersonsIR calibration100 and POP calibration200; percentile+CLAHE was
  not executed because CLAHE degraded both calibration domains. Gaussian
  radius 1.0 was frozen by summed AP75 rank before protected evaluation.
- Inference-only Gaussian was effectively neutral on ForestPersonsIR val600:
  AP/AP75 changed 0.5435/0.5622→0.5473/0.5637. Recalibration raised FP/image
  0.2250→0.3217; the historical 0.61 threshold gave recall0.9917 and
  FP/image0.2283. On historically examined test1376 Gaussian reached
  AP0.3781, AP750.2970 and recall0.8763 at fixed0.61 versus identity
  0.3678/0.2813/0.8694, but FP/image was borderline0.42515 and sequence076
  remained weak. POP test900 worsened AP/AP75/recall
  0.1193/0.0374/0.4495→0.1134/0.0362/0.4408; FP/image remained 1.2100.
- A matched one-epoch train400 continuation used identical initialization,
  seed, manifest and 100 optimizer steps. Gaussian versus identity val600
  AP75 fell 0.6112→0.5792, AR100 0.6535→0.6485, post-NMS IoU75 coverage
  458→446/600 and FP/image rose 0.2400→0.3367. Canonical identity
  preprocessing is retained. The final aggregate W&B run `0dpg62ak` contains
  nine native tables and 17 charts; no datasets, images, predictions or
  checkpoints were uploaded. See
  `docs/reports/phase16a11_thermal_preprocessing_2026-12-02.md`.

- Completed Phase 16A.10 multi-dataset training on 2026-11-30. Frozen nested
  B200 manifests contain 200 POP target images/671 persons across 12 scenes and
  200 ForestPersonsIR source images/428 persons across 12 sequences, with zero
  protected-role overlap. Target-only and balanced 1:1 mixed arms used the
  preserved source checkpoint, two epochs and exactly 100 optimizer steps;
  target exposure was 400 in both arms. Training took 106.6/217.2 s at
  1.42/1.68 GiB peak MPS.
- On historically exposed POP test900, target-only/mixed B200 reached
  AP 0.1211/0.1118, AP75 0.0290/0.0307, recall 0.4712/0.4739 and FP/image
  0.9689/1.4122. Mixed B200 recovered/lost 95/50 GT versus mixed B100 but did
  not improve AP/AP75, tiny recall (0.035) or FP control. Target-only B200 was
  the better POP trade-off but still exceeded the 0.425 target.
- On historically examined ForestPersonsIR test1376, target-only/mixed B200
  reached AP 0.2582/0.3472, AP75 0.1645/0.2829, recall 0.7204/0.8199,
  R20 0.7282/0.8523, R40 0.8799/0.9239 and FP/image 0.9150/0.6882. Mixed B200
  mitigated target-only forgetting but was weaker than mixed B100 and lost 76
  net source GT. Shared calibration thresholds met 0.3867 FP/image on the
  combined calibration sets but failed budget transfer on both tests. No
  compatible third thermal dataset was available; raw/pre-NMS coverage is not
  recoverable from saved post-NMS exports.
- Accepted online W&B runs are `sjc1xs08`, `cqjt8ci1`, `o40ugurf`,
  `pnwzyvv2`, `whg5squ9`, `vo0byy70`, `x0tfu1sd`, `h0c4hfbv`, `gpyuse2n`
  and aggregate evidence run `imk49pxw`; no project media or model/data
  artifacts were uploaded. See
  `docs/reports/phase16a10_multi_dataset_training_2026-11-30.md`.

- Finalized native W&B tracking, historical evidence recovery, and the corrected
  research presentation on 2026-11-28 without new training or inference. The
  centralized tracker now logs step/epoch histories, evaluation summaries,
  automatic native evaluation tables/charts, aggregate comparison tables, and
  atomic local JSON/CSV evidence. Actual experiments remain
  online-by-default and fail closed; offline mode is explicit. Dataset images,
  predictions, annotations, caches, checkpoints, and credentials remain
  prohibited uploads.
- Recovered 215 W&B runs from the authenticated Forge project: 204 finished,
  8 failed, 2 killed, and 1 crashed. Registry/run-state/name filtering retained
  75 finished non-smoke primary runs. The 208 normalized benchmark rows
  produced zero directly comparable discrepancies. Final retrospective run
  `ywqsor2o` records 484 verified scalar rows, 16 comparison tables, seven
  supplemental tables and 61 native W&B chart logs with zero new
  training/inference. Six authentic W&B browser captures were retained locally;
  five are embedded in the final presentation. Direct native panel-image export
  is not supported by the used API and was not fabricated.
- Generated the expanded local benchmark workbook and a corrected 38-slide W&B
  evidence presentation containing 36 unique raster assets (31 research
  images/masks/predictions plus five authentic W&B captures). See
  `docs/reports/wandb_tracking_architecture_2026-11-28.md`; large exports remain
  under `/Users/canberk/Desktop/LogXY/experiment_tracking/`; final PPTX/PDF
  outputs remain under repository-local `presentation_output/` and outside Git.

- Completed Phase 16A.9 scale-aware training on 2026-11-27. The bounded
  single-seed POP experiment reused the exact Phase 16A.5.1 mixed source-target
  control and tested target-only deterministic multi-scale training
  (512/672/832) plus target-only `<32` px object-centric cropping. Both arms
  preserved the frozen DINOv3 ViT-S/16 + Full-MVR + FCOS architecture, replay
  manifests, 200 target/200 source exposures and 50 optimizer steps.
- On historically exposed POP test900, A/B/C AP was
  0.1193/0.1137/0.0972, AP75 0.0374/0.0335/0.0317, recall
  0.4495/0.4293/0.3810 and tiny recall 0.035/0.035/0.025. Saved post-NMS
  IoU75 coverage was 0.1440/0.1359/0.1293; no arm met the transferred FP
  target (1.2211/1.1656/1.1489). B recovered/lost 14/51 control GT and C
  7/133. POP has no compatible visibility annotations.
- On historically examined ForestPersonsIR test1376, A/B/C AP was
  0.3710/0.3678/0.3763, AP75 0.3141/0.3049/0.3048, recall
  0.8681/0.8605/0.8802 and FP/image 0.5342/0.5814/0.5283. B/C training took
  127.3/117.0 s at 2.28/1.82 GiB peak MPS. D/E/F, LoRA, YOLO and RGB/thermal
  extensions remain unexecuted. W&B runs and limitations are documented in
  `docs/reports/phase16a9_scale_aware_training_2026-11-27.md`.

- Completed Phase 16A.8 visibility-aware training on 2026-11-27. Historical
  train5000 visibility sampling was not repeated; the genuinely new train400
  arms tested normalized positive-only visibility-weighted focal loss (C) and
  its interaction with visibility sampling (D) against the exact Phase 13/
  16A.7 control. All arms used 20 epochs/8,000 exposures, seed 20261012 and the
  canonical Frozen DINOv3 ViT-S/16 + Full-MVR + shared FCOS architecture.
- Val600 A/C/D AP was 0.1735/0.1926/0.2002, AP75
  0.0547/0.0562/0.0858, recall 0.5461/0.5754/0.5207, R20
  0.2471/0.2931/0.2529 and R40 0.4471/0.4882/0.4059. C met calibration FP
  budget but narrowly overshot val at 0.4283; D met it at 0.3750 while losing
  recall and R40/R100. C recovered/lost 51/29 baseline GT; D 53/72. Mixed
  occlusion from Phase 16A.7 remains the strongest balanced budget-compliant
  train400 result.
- C/D training took 446.2/433.6 s at about 1.18 GiB peak MPS. W&B runs are
  `u9up7xgj`, `sfkyyjvw`, `8j3aaiwz`, and `6bcenxib`, with zero media/artifact
  uploads. holdout and thermal extensions were not run. See
  `docs/reports/phase16a8_visibility_aware_training_2026-11-27.md`.

- Completed the bounded Phase 16A.7 ForestPersons RGB occlusion-aware
  augmentation study on 2026-11-27. Historical object-aware cutout and the
  three-seed vegetation confirmation were not repeated. New matched train400
  arms tested deterministic global Random Erasing and a mixed original/random/
  moderate-object-aware policy against the verified Phase 13 Frozen-MVR B400
  control, using identical initialization, seed, 20 epochs and calibration200-
  only threshold selection.
- On val600, control/random/mixed AP was 0.1735/0.1830/0.1935, AP75
  0.0547/0.0569/0.0651, recall 0.5461/0.5567/0.5754, R20
  0.2471/0.2931/0.2816 and R40 0.4471/0.4706/0.4882. Random Erasing exceeded
  the transferred FP budget at 0.4567 FP/image. Mixed remained within budget at
  0.4100, improved raw IoU75 coverage 53.40%→56.48%, recovered/lost 59/37
  control GT and nearly preserved R100 (0.7830→0.7783).
- Random/mixed used 194/129 augmented images and 206/271 originals; mixed
  contains 96 random-erased and 33 object-aware images. Synthetic bbox coverage
  was never treated as visibility. New feature extraction took 196.9/200.8 s,
  training 907.8/654.5 s, and peak training MPS was 1.10 GiB. All accepted W&B
  runs uploaded zero media/artifacts. holdout1200 evaluation is blocked because
  cleanup removed all 1,200 required final/MVR caches; no target result was
  produced and large caches were not regenerated. See
  `docs/reports/phase16a7_occlusion_aware_augmentation_2026-11-27.md`.

- Completed the bounded Phase 16A.6 thermal-trained YOLO11s baseline on
  2026-11-26–27. Independent standard-pretrained train400/train1000 arms used
  20 epochs, final-epoch checkpoints, calibration100-only thresholds and
  mandatory online W&B. A train3000 arm completed epoch 1 but was interrupted
  during epoch 2 after measured cost projected beyond 100 minutes; it is
  preserved and explicitly unevaluated.
- On val600, thermal YOLO train400/train1000 reached AP 0.6986/0.7796, AP75
  0.8352/0.9435, AR100 0.7688/0.8225 and recall 0.9383/0.9933. train400 met the
  FP budget at 0.4050; train1000 transferred to 0.4817 and was not retuned.
  Historical Frozen train1000 and LoRA train3000 AP75 are 0.5622/0.6095.
- On historically examined test1376, train1000 YOLO reached AP/AP75/recall
  0.6172/0.7147/0.9594 versus Frozen 0.3678/0.2813/0.8694 and LoRA
  0.3769/0.3335/0.8662, but all three exceeded 0.425 FP/image; YOLO was 0.7253.
  Train1000 test R20/R40 is 0.9799/0.9729 and IoU75 candidate coverage 79.39%.
- POP strict zero-shot remains poor: YOLO train1000 AP 0.0174, recall 0.1370
  and 2.7889 FP/image. It slightly exceeds DINO zero-shot AP but has much worse
  FP control. W&B runs are documented in
  `docs/reports/phase16a6_thermal_yolo_training_2026-11-26.md`.

- Completed Phase 14 alternative-detector and EfficientAD work on 2026-11-20.
  A new COCO-pretrained RT-DETR-L train400 pilot ran for 20 fixed epochs/8,000
  MPS optimizer steps with final-epoch selection and online W&B. Training took
  68.7 minutes, peak reported MPS memory was about 2.86 GiB, and inference
  averaged 81.7 ms/image. PyTorch used documented CPU fallback for
  `grid_sampler_2d_backward`; all losses and gradients remained finite.
- On calibration-locked val600, RT-DETR-L reached AP/AP75/AR100
  0.4443/0.4433/0.6423, recall 0.7957, R20/R40 0.6149/0.7353 and 0.4617
  FP/image. Calibration200 selected threshold 0.26 at 0.410 FP/image, so the
  unchanged val600 point exceeded the 0.425 target and was not retuned. Native
  top-300 query coverage was 95.33% at IoU50 and 69.03% at IoU75;
  score-best-IoU Spearman was 0.6554. The matched train400 Frozen MVR reference
  was AP/AP75/AR100 0.1735/0.0547/0.3387, recall 0.5461 and 0.3733 FP/image.
  This is single-seed bounded evidence, not a train5000 or scene-disjoint
  conclusion.
- Reused the completed masked-background EfficientAD-S adaptation rather than
  retraining it: patch AUROC/AP remains 0.6018/0.0339 versus RX
  0.5787/0.0314 and patch-kNN 0.8037/0.1338. A calibration200-only connected-
  component proposal check recovered no calibration person and produced zero
  val600 proposals/recall/AP, confirming that patch ranking is not a usable
  person-box detector. Deformable R-CNN/Deformable DETR remain blocked by
  faithful CUDA operators; DEIMv2 zero-shot and custom MVR-DETR historical
  results were preserved rather than repeated.
- Accepted W&B runs were RT-DETR training `vrcm8n1x`, evaluation `jf4tv5xu`
  and EfficientAD proposalization `b2o7miln`; all synced zero media/artifacts.
  See `docs/reports/phase14_alternative_detectors_efficientad_2026-11-20.md`
  and `docs/benchmarks/phase14_alternative_detectors_efficientad_20261120.*`.

- Completed the bounded Phase 13 ForestPersons RGB label-efficiency study on
  2026-11-20. Exact nested B100/B400/B1000/B3000/B5000 prefixes contain
  142/520/1,303/3,875/6,431 people and have zero filename overlap with
  calibration200 or val600. Calibration and validation are image-disjoint but
  share scene folders; scene-disjoint generalization is not claimed.
- Evaluated Frozen Full-MVR at all five budgets, independently initialized q/v
  LoRA at B100, and YOLO11s at B100/B1000 using one seed, 20 fixed epochs,
  final-epoch checkpoints and calibration-only threshold selection. This is a
  partial single-seed matrix; unexecuted LoRA/YOLO cells are resource-limit
  gaps rather than negative results.
- Frozen AP/AP75/recall increased from 0.0844/0.0151/0.3231 at B100 to
  0.3353/0.2169/0.8358 at B5000, with a B3000-B5000 plateau and slight
  recall/R20/R40 decline. At B100, LoRA reached
  0.1393/0.0259/0.5127 versus YOLO11s 0.2881/0.2395/0.6222. YOLO B1000 reached
  AP 0.4604, AP75 0.4306, recall 0.8785, R20 0.7644 and R40 0.8588. The
  executed evidence does not show a DINOv3 label-efficiency advantage over
  YOLO11s; LoRA does improve over Frozen at B100.
- All rows met FP/image <=0.425 on calibration200, but only Frozen B100/B400
  remained within budget on val600. The remaining rows transferred to
  0.435-0.528 FP/image and were not retuned on validation. Accepted online W&B
  runs uploaded zero media/artifacts. See
  `docs/reports/phase13_few_shot_label_efficiency_2026-11-19.md` and
  `docs/benchmarks/phase13_few_shot_label_efficiency_20261120.{json,csv}`.

- Completed Phase 11 pose, season, visibility and acquisition robustness on
  2026-11-19 using saved predictions only; no inference, training, threshold
  tuning or weight changes were performed. Online W&B run `0uynr5k9` synced
  scalar metrics/configuration and zero media/artifacts.
- RGB holdout1200 contains 1,461 GT with verified pose
  lying/sitting/standing = 247/986/228, visibility 20/40/70/100 =
  341/330/343/447 and fall/summer/winter = 186/1,063/212. Walking is absent.
  YOLO/Frozen/LoRA AP is 0.5710/0.3628/0.3660, AP75
  0.6247/0.2741/0.2657, recall 0.9062/0.8371/0.8392 and FP/image
  0.3367/0.3750/0.3933. R20 is 0.7859/0.6305/0.6452 and R40 is
  0.8818/0.7758/0.7818. Visibility is the strongest consistent weakness;
  season is strongly confounded by sequence, camera, place and visibility.
- Thermal test1376 contains only lying/standing and summer images. Frozen/LoRA
  AP75 is 0.2813/0.3335, recall 0.8694/0.8662 and FP/image
  0.4397/0.5756. Sequence076 dominates failure at recall 0.7534/0.6888 and
  FP/image 0.9276/1.1194. Thermal season, weather and camera comparisons are
  unsupported; no matching YOLO predictions exist on this locked test.
- Added `src/forestpersons/robustness.py`,
  `scripts/analyze_phase11_pose_season_visibility.py`, focused tests, portable
  config and benchmark metadata. See
  `docs/reports/phase11_pose_season_visibility_robustness_2026-11-19.md`.
- Phase 11 validation passed: 7 focused tracking/robustness tests and the
  maintained `tests/` suite with 487 passed and 3 skipped, plus Python
  compilation, metric-transcription, JSON/CSV and `git diff --check` checks.
  Unscoped repository-wide pytest discovery additionally finds vendored
  DEIMv2 and top-level environment probes whose optional TensorBoard and
  Ultralytics dependencies are not installed in the DINOv3 environment; they
  are outside the maintained suite.

- Completed Phase 10E automatic silver-label hard-negative learning on
  2026-11-19 without using any Phase 10C label or protected ForestBelongings
  image for fitting, calibration, feature selection or model selection.
  Train/calibration used 6,369/234 reliable ForestPersons GT-matched positives
  and 358/274 conservative belonging-overlap silver negatives. Silver labels
  are explicitly noisy proxies, not verified false positives.
- Trained fixed 5-parameter logistic and 49-parameter MLP geometry filters with
  train-only normalization and calibration-only thresholds. On scene216,
  baseline/logistic/MLP AP was 0.43604/0.43605/0.43512; AP75
  0.33543/0.33543/0.33544; recall/R20/R40 stayed
  0.88225/0.74194/0.63158, and FP/image stayed 0.48611. No detector-quality
  improvement was measured.
- After freezing models and thresholds, protected ForestBelongings overlap
  candidates fell 1,114→1,058 logistic and 1,114→1,079 MLP while released-
  person TP stayed 10/29. These 5.03%/3.14% changes are proxy overlap
  suppression, not verified-FP rates. On the enriched Phase 10C set, only 3/60
  and 5/60 reviewed cases were suppressed; Frozen-only counts were 1/17 and
  2/17. Neither filter is adopted.
- Cross-dataset screening of 5,416 ForestPersons and 539 ForestBelongings
  images found zero exact SHA-256 overlap and zero dHash-distance <=2 pairs.
  Online W&B runs `8ks9v1qa` and `zmsrxa53` logged scalar/config data with zero
  media/artifact uploads. See
  `docs/reports/phase10e_silver_hard_negative_filtering_2026-11-19.md`.
- Phase 10E validation passed: 27 focused tests, 484 maintained tests with 3
  skips, Python compilation, JSON/CSV parsing, checkpoint/manifest integrity,
  and `git diff --check`.

- Completed the executable, leakage-safe portion of Phase 10D on 2026-11-19.
  Verified all 60 protected Phase 10C reviews as
  `confirmed_belonging_false_positive`, while preserving provenance: 54 one-
  operation bulk rows, five legacy individual rows and one individual
  correction. These selectively sampled protected labels remain excluded from
  fitting and calibration.
- Acquired only 539 official-train ForestBelongings images (565,150,045 bytes)
  and created metadata-derived acquisition-group-disjoint training/calibration/
  development-evaluation partitions of 325/169/45 images with 40/10/17 person
  boxes. The combined manifest SHA-256 is
  `67bf035de93f0f95a466c6464570c4bb1eb7ac04aa4ff9eee3bb6f44f6b0d4e4`;
  no protected primary-evaluation group overlaps.
- Ran unchanged Frozen-MVR, LoRA-MVR and YOLO11s development inference and
  evaluation with online W&B. At historical thresholds they matched 10/10/14
  of 67 released person boxes and produced 458/456/280 belonging-overlap review
  candidates. Prepared separate 120/60/60-case training/calibration/
  development-evaluation review packages spanning confidence, category and
  detector-agreement strata. All 240 cases remain unreviewed; automatic GT
  overlaps are not human labels.
- With zero independently verified training positives and negatives, no
  logistic/MLP filter, calibration, ForestPersons comparison, or protected
  evaluation was run. The code and review workflow are ready, but supervised
  work is blocked pending independent human labels. See
  `docs/reports/phase10d_hard_negative_filtering_2026-11-19.md`.
- Phase 10D validation passed: 22 focused tests and the complete maintained
  `tests/` suite (479 passed, 3 skipped), Python compilation, JSON/JSONL/CSV
  parsing, checkpoint/manifest hashes, and `git diff --check`. Root-wide pytest
  also discovers optional vendor/exploratory tests whose absent tensorboard and
  ultralytics dependencies are outside the maintained DINO test environment.

- Extended Phase 10C on 2026-11-19 with an explicit bulk-review workflow after
  the user reported that all 60 selected detections are false person
  detections. This is recorded as one user statement, not 60 claims of
  individual visual verification; no belonging/other/ambiguous subtype was
  inferred or written automatically.
- The local interface now supports Select All/Select Unreviewed and one-
  confirmation bulk assignment for `confirmed_belonging_false_positive`,
  `other_confirmed_false_positive`, or `ambiguous`. Bulk rows record reviewer,
  timestamp, operation ID, scope and method. Atomic collision checks prevent
  silent replacement of existing reviews; explicit individual corrections
  remain possible. The 1,179-image partition stays excluded from fitting and
  calibration, and no classifier was trained.
- The preserved local review store already contained six individually saved
  `confirmed_belonging_false_positive` records. Bulk application of the same
  label to all 60 preserves those six records and writes only the remaining
  54; a conflicting bulk label is rejected. No structured label was applied
  automatically in this implementation task.

- Completed the available Phase 10C review-infrastructure work on 2026-11-19
  without inventing labels or training on the Phase 10B holdout. The frozen
  60-case package has 57 unique images and 56 model disagreements. At initial
  package generation it had zero reviews; six individual belonging-FP reviews
  were subsequently saved, while all held-out rows still yield zero
  training-eligible hard negatives. A local v3 package now
  restores stable model/image/box/score detection IDs and shows original RGB,
  released GT/target overlays and all three fixed-threshold detectors.
- Added a dependency-light local interface with validated five-way labels,
  reviewer/timestamp/notes, atomic save/resume, confirmed-label export,
  duplicate/group checks and code-level protection for all 1,179 held-out
  Phase 10B images. No leakage-safe reviewed development set exists, so no
  filter, threshold selection, ForestPersons filtered evaluation or W&B run
  was performed. See
  `docs/reports/phase10c_manual_review_hard_negative_filtering_2026-11-19.md`.

- Completed Phase 10B ForestBelongings acquisition and experimental evaluation
  on 2026-11-18/19. User-reported supervisor authorization for LogXY research
  was recorded without claiming independently verified publisher permission.
  Authenticated revision `380f4c8` supplied exactly 4,486 readable validation
  JPEGs (1,379,813,213 bytes); zero paths, dimensions or files failed. The
  frozen manifest hash remained
  `3f5852b7a5caf95714e23b7b44856a7d28db269f51e2879f6b76a002fae1935a`,
  and only its 1,179 primary-eligible images were inferred.
- At immutable historical thresholds, YOLO/Frozen-MVR/LoRA-MVR produced
  817/1,114/1,154 belonging-overlap review candidates and matched 4/10/10 of
  the 29 released person boxes. Clothes dominated (479/663/688 candidates),
  but **zero candidates are reported as confirmed false positives** because
  label completeness is unverified and manual review is pending. A local
  60-case package contains 56 cross-model disagreements and was not uploaded.
- Global threshold sensitivity reduced overlap candidates only by materially
  degrading ForestPersons val600 recall and low-visibility recall. For example,
  Frozen 0.59→0.65 reduced candidates 1,114→866 but recall/R20/R40
  0.8411/0.6149/0.8235→0.7770/0.5402/0.7235; LoRA showed the same trade-off.
  No mitigation was adopted, and no hard-negative classifier or FCOS adaptation
  was trained without reviewed negatives. Nine online W&B runs logged scalar
  metadata only. See
  `docs/reports/phase10b_forestbelongings_evaluation_2026-11-18.md`.

- Completed the executable metadata and infrastructure portion of Phase 10
  ForestBelongings confusion analysis on 2026-11-17. Authenticated access to
  revision `380f4c82be633135bd73dcc477efa928d5738842` was reverified; the remote
  repository has 31,904 files/10,907,199,768 bytes, while the local cache still
  contains only about 12 MiB of metadata and four COCO JSONs. No JPEG is local.
  ForestBelongings intended-use authorization equivalent to ForestPersonsIR is
  still not recorded, so no download, inference, training or W&B run occurred.
- Verified the seven classes and scored totals: person 254, clothes 21,897,
  hat 3,888, gloves 3,204, bag 5,315, shoes 4,924 and etc 349. Across 31,897
  images/40,527 annotations there are 696 crowd/ignore boxes, zero invalid
  boxes, missing image references or duplicate filenames, and 3,233 images
  without annotations. Empty/unmatched regions are not assumed person-free.
- Added a conservative acquisition-group audit. Although exact sequence IDs
  are split-disjoint, 3 of 19 validation acquisition groups overlap train;
  3,307/4,486 validation images are marked overlap-limited, leaving 1,179
  primary-eligible candidates. The frozen manifest SHA256 is
  `3f5852b7a5caf95714e23b7b44856a7d28db269f51e2879f6b76a002fae1935a`.
  Implemented strict person one-to-one matching, crowd ignores, mutually
  exclusive belongings-overlap candidates, ambiguity preservation, manual
  review gating for hard negatives and a W&B-required saved-prediction entry
  point. See `docs/reports/phase10_forestbelongings_confusion_2026-11-17.md`.

- Completed Phase 9 RGB–thermal feasibility consolidation on 2026-11-17
  without model training, inference, downloads or checkpoint changes. AOS
  integral images are the only local verified common-coordinate paired source:
  9,612 renderings per modality but only 18 independent scene products. Its
  existing matched test10/57-GT experiment remains negative for fusion:
  thermal-only AP/recall 0.2628/0.4561, mean fusion 0.1218/0.0877 and
  validation-selected thermal-weighted alpha0.90 0.2492/0.3684.
- RGBTDronePerson has 6,125 same-filename pairs but remains unregistered and
  not verified scene-disjoint: median cross-modal center shift is 12.04 px,
  same-coordinate IoU 0.0332, 53 validation pairs are strong train
  near-neighbors, and the held-out image-only registration pilot did not meet
  its success/residual gate. ForestPersons RGB and ForestPersonsIR are
  unpaired; their RGB and thermal metrics remain protocol-separated. SARD is
  RGB-only.
- Public-source discovery identified NII-CU MAPD as the strongest next paired
  candidate: 5,880 officially homography-aligned RGB+FIR UAV pairs, RGB-frame
  boxes and occlusion/modality-visibility fields in a 9.1 GB labeled archive.
  It is not local, and CC BY-NC-SA 3.0 intended-use authorization plus a
  sequence/residual-registration audit are required before training. WiSARD
  exposes 15,453 temporally synchronized pairs but does not establish spatial
  registration on its public page. No new W&B run was created because Phase 9
  executed no model experiment. See
  `docs/reports/phase9_rgb_thermal_feasibility_2026-11-17.md`.

- Completed Phase 7 thermal confidence calibration and localization analysis
  on 2026-11-17 without detector/backbone training or box-coordinate changes.
  The immutable protocol
  `phase7_thermal_confidence_localization_v1_20261117` split calibration
  sequence056 chronologically into fit50/tune50 and used val600
  sequences052/073/077 only as an already-examined development diagnostic.
  Locked test sequences055/076/084 were not accessed.
- Historical val600 operating points remain strongest: train1000 frozen
  AP/AP75/recall/FP-image 0.5435/0.5622/0.9933/0.2250 and train3000 LoRA
  0.5780/0.6095/0.9983/0.3650. Monotonic Platt reduced ECE from
  0.1496 to 0.0332 frozen and 0.1452 to 0.0229 LoRA, but preserved ranking/AP
  and tune50 thresholds raised FP/image to 0.3017 and 0.5350. Class-temperature
  scoring modestly improved score-IoU correlation but did not provide a robust
  operating improvement; factorized class/centerness Platt materially degraded
  AP, AP75, NMS retention and FP control.
- Raw/top300 candidate coverage is complete at IoU50 and includes 547 frozen
  and 563 LoRA IoU75-covered GT. Baseline NMS retains only 442 and 461,
  respectively, losing 105/102 strict-localization opportunities while losing
  no IoU50 coverage. Sequence052 remains the development FP concentration:
  frozen/LoRA both recall 200/200 GT but produce 87/136 FP. Available intensity
  and contrast statistics do not support a validated acquisition-aware
  calibrator. Online W&B runs `7wef4j9d`, `nzut3xni`, `p31x0oyg`, and
  `yqau8e4p` logged metrics/config only. See
  `docs/reports/phase7_thermal_confidence_localization_2026-11-17.md`.

- Completed Phase 6 ForestPersonsIR thermal generalization and calibration
  transfer on 2026-11-17 without training or weight changes. The selected
  train1000 frozen checkpoint SHA256
  `62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650`
  retained calibration threshold 0.61; train3000 q/v-LoRA SHA256
  `1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383`
  retained threshold 0.58. The protocol was frozen before inference as
  `phase6_thermal_generalization_v1_20261117`, SHA256
  `bf0548263e3a165f62863f0fa7edb4dc872c378fbf910ac0e4056746b01a2bf0`.
- The accessible thermal inventory has no genuinely untouched sequence:
  training uses 045/046/047/048/059/060/062/063/068/069/078/079,
  calibration 056, validation 052/073/077, and previously evaluated test
  055/076/084. Phase 6 therefore reports a **previously exposed locked final
  assessment**, not a researcher-unseen independent benchmark. Exact
  split-qualified paths and bytes remain disjoint; physical scene independence
  beyond official sequence IDs is unverified.
- On pooled test055/076/084 (1,376 images, 1,577 GT), frozen versus LoRA
  AP/AP75/AR100 was 0.3678/0.2813/0.4798 versus
  0.3769/0.3335/0.4856. At immutable thresholds, recall/R20/R40/FP-image was
  0.8694/0.9463/0.9323/0.4397 versus
  0.8662/0.9094/0.9611/0.5756. LoRA retained the strict-localization benefit
  (788 versus 736 saved IoU75-covered GT), while frozen retained the lower-FP
  characteristic. Neither transferred threshold met 0.425 FP/image; sequence076
  dominated with 0.9276 frozen and 1.1194 LoRA FP/image.
- Existing sequence052 development predictions confirm 200/200 recall for
  both but 87 frozen versus 136 LoRA FP. Pre-NMS/NMS-only causality is not
  measurable because preserved candidates are post-top300/NMS. Online W&B
  runs `1tj2ilc4` and `sq4wjdo3` logged metrics/config only. See
  `docs/reports/phase6_thermal_generalization_2026-11-17.md` and
  `docs/benchmarks/phase6_thermal_generalization_20261117.json`.

- Completed Phase 5 ForestPersonsIR thermal data scaling on 2026-11-17.
  Built deterministic nested train400/train1000/train3000 subsets from official
  revision `19ae63eadbaabf83e72ac499be3f9fb554f287a1`, excluding calibration056,
  val052/073/077 and locked test055/076/084. Counts are 400/1,109 people,
  1,000/2,338 and 3,000/6,770; manifests are sequence-disjoint from development,
  exact-duplicate clean and preserve train400 exactly. Locked test images were
  not accessed.
- Trained the complete six-cell frozen-versus-q/v-LoRA matrix with matched seed
  20261116, initialization, 750 optimizer steps and 3,000 image exposures per
  cell. All runs were finite and online W&B tracked; one train400 LoRA process
  interruption was resumed from preserved optimizer/model state. Frozen used
  923,622 trainable parameters and approximately 1.46 GiB peak MPS; LoRA added
  73,728 parameters and used approximately 3.36 GiB.
- Calibration100-locked val600 results (AP/AP75/recall/FP-image): train400
  frozen 0.4662/0.4242/0.9900/0.5283, train400 LoRA
  0.4949/0.4679/0.9900/0.6283; train1000 frozen
  0.5435/0.5622/0.9933/0.2250, train1000 LoRA
  0.5464/0.5619/0.9950/0.3717; train3000 frozen
  0.5485/0.5461/0.9983/0.2317, train3000 LoRA
  0.5780/0.6095/0.9983/0.3650. R20/R40 reached 1.0 for every train1000 and
  train3000 arm. train3000 LoRA is strongest for AP/AP75/AR; train1000 frozen
  offers the lowest FP cost. Both train400 arms fail the transferred 0.425
  budget; all larger-data arms satisfy it in aggregate.
- Saved post-NMS/top300 IoU75 coverage is 386/408, 442/444 and 435/461 for
  frozen/LoRA at 400/1000/3000. train3000 LoRA therefore adds 26 accurately
  localized candidates over its matched frozen control. Score-IoU correlation
  remains weak. Sequence052 still exceeds the FP budget even when aggregate
  val600 passes, so independent generalization is not claimed. See
  `docs/reports/phase5_thermal_data_scaling_2026-11-16.md` and
  `docs/benchmarks/phase5_thermal_data_scaling_20261117.json`.

- Read the LogXY internship PDF and extracted the ForestPersons-specific scope.
- Inspected the existing project directory.
- Confirmed `test_dinov3.py` exists and left it unchanged.
- Verified that the directory is not currently a Git repository.
- Checked Python environments:
  - `python3` points to framework Python 3.13.7 and lacks Torch/Transformers.
  - `python` points to Anaconda Python 3.13.5 and has Torch 2.9.0, torchvision
    0.24.0, Pillow, matplotlib, NumPy, pandas, and pytest.
- Verified from Hugging Face documentation that `etri/ForestPersons` is gated,
  CC BY-NC-SA 4.0 for non-commercial research, and approximately 47.6 GB.
- Added a lightweight COCO-style ForestPersons dataset loader.
- Added a ground-truth visualization script that requires real local dataset
  files.
- Added synthetic tests for loader behavior and validation.
- Ran `PYTHONPATH=src python -m pytest tests -q`: 2 tests passed.
- Ran `PYTHONPATH=src python -m py_compile src/forestpersons/*.py scripts/visualize_forestpersons.py`.
- Inspected official ForestPersons annotation JSON files located at
  `data/annotations/train.json`, `data/annotations/val.json`, and
  `data/annotations/test.json`.
- Confirmed official COCO-style structure:
  - Top-level keys: `info`, `licenses`, `images`, `annotations`, `categories`.
  - Image records: `id`, `file_name`, `width`, `height`.
  - Annotation records: `id`, `image_id`, `category_id`, `bbox`, `iscrowd`,
    `area`, `attributes`.
  - ForestPersons metadata is nested in `attributes`: `camera`, `weather`,
    `season`, `place`, `pose`, `visibility_level`.
- Updated the loader to recognize categories via `supercategory=person` and to
  flatten official `attributes` into per-annotation `metadata` while preserving
  the original `attributes` dictionary.
- Updated the visualization script default root to `data` and labels to include
  `visibility_level`.
- Added real-annotation tests for the official train, validation, and test JSON
  files.
- Ran `PYTHONPATH=src python -m pytest tests -q`: 5 tests passed.
- Ran `PYTHONPATH=src python -m py_compile src/forestpersons/*.py scripts/visualize_forestpersons.py tests/*.py`.
- Recorded the user's clarification that the literature review is already
  complete. The user has studied DINOv3, DINOv2, DINO-WM, ForestPersons,
  Weitefeld, and the other relevant papers/datasets from the internship PDF;
  future work should focus on implementation and evaluation rather than
  restarting theoretical research.
- Updated `scripts/visualize_forestpersons.py` so it samples only locally
  available image files by default, which supports small approved image subsets.
- Inspected the official Hugging Face image directory structure via metadata:
  `images/<sequence_folder>/<sequence_folder>-####.jpg`.
- Selected and downloaded an approved 32-image validation subset into
  `data/images/`, preserving official relative paths.
- The selected subset targets 8 validation images each for visibility levels 20,
  40, 70, and 100.
- Downloaded/verified image bytes: 15,364,484 bytes, approximately 14.65 MiB.
- Saved the subset manifest to
  `outputs/visualizations/forestpersons_val_subset_manifest.json`.
- Verified all 32 downloaded files with PIL image loading, expected byte sizes,
  RGB mode, image dimensions from `val.json`, and annotation matching.
- Verified the local subset contains 48 matched validation annotations, with
  annotation visibility counts: 20 = 10, 40 = 11, 70 = 11, 100 = 16.
- Ran the real-image visualization script on 10 locally available validation
  images and saved the result to
  `outputs/visualizations/forestpersons_val_gt_preview.png`.
- Ran `PYTHONPATH=src python -m pytest tests -q`: 5 tests passed.
- Created isolated YOLO environment `.venv-yolo` with `--system-site-packages`
  to reuse existing Torch, then installed `ultralytics` and `opencv-python`.
- Verified YOLO environment imports: Torch 2.9.0, torchvision 0.24.0,
  Ultralytics 8.4.175, OpenCV 5.0.0, NumPy 2.5.3, Pillow 11.1.0, matplotlib
  3.10.0.
- Added `scripts/evaluate_yolo11_forestpersons.py`, a reproducible pretrained
  YOLO11 evaluator for the local ForestPersons subset.
- Ran pretrained YOLO11n smoke test on the 32 downloaded validation images with
  confidence threshold 0.25, IoU matching threshold 0.50, image size 960, and CPU
  inference.
- Saved YOLO11n results under
  `outputs/yolo11_baseline/yolo11n_conf025_iou050_img960/`.
- YOLO11n smoke-test metrics:
  - Overall: 48 GT, 18 TP, 4 FP, 30 FN, recall 0.3750, precision 0.8182.
  - Visibility 20: 10 GT, 0 TP, 2 FP, 10 FN, recall 0.0000, precision 0.0000.
  - Visibility 40: 11 GT, 2 TP, 1 FP, 9 FN, recall 0.1818, precision 0.6667.
  - Visibility 70: 11 GT, 3 TP, 0 FP, 8 FN, recall 0.2727, precision 1.0000.
  - Visibility 100: 16 GT, 13 TP, 1 FP, 3 FN, recall 0.8125, precision 0.9286.
- Saved YOLO11 visual comparisons for 16 images plus a contact sheet at
  `outputs/yolo11_baseline/yolo11n_conf025_iou050_img960/comparison_contact_sheet.jpg`.
- Ran `PYTHONPATH=src .venv-yolo/bin/python -m py_compile src/forestpersons/*.py scripts/visualize_forestpersons.py tests/*.py`.
- Ran `PYTHONPATH=src .venv-yolo/bin/python -m pytest tests -q`: 5 tests passed.
- Reorganized the project layout:
  - Internship specification PDFs moved to `docs/specs/`.
  - Research papers moved to `docs/papers/`.
  - Demo images moved to `assets/sample_images/`.
  - YOLO weights moved to `models/`.
  - DINOv3 exploratory output images moved to `outputs/dinov3_exploration/`.
  - Legacy YOLO exploratory runs moved to `outputs/yolo_exploration/`.
- Updated `test_dinov3.py`, `test_yolo.py`, and
  `scripts/evaluate_yolo11_forestpersons.py` to use the organized paths.
- Added `scripts/create_forestpersons_val_subset.py` for reproducible
  validation subset manifest generation.
- Added `scripts/download_forestpersons_subset.py` for approved manifest-based
  image downloads with size, RGB mode, and dimension verification.
- Added `scripts/run_yolo11_validation_grid.py` to run YOLO11n/YOLO11s over
  confidence thresholds 0.05, 0.10, and 0.25 using the same manifest.
- Updated `scripts/evaluate_yolo11_forestpersons.py` to report inference time
  and false positives per image.
- Prepared a proposed 600-image ForestPersons validation subset manifest at
  `outputs/subsets/forestpersons_val_600_seed20261010_manifest.json`.
  Selection seed: 20261010. Target: 150 images per visibility level.
  The resulting image-level targets are exactly 150 each for visibility 20, 40,
  70, and 100. Actual annotation counts are 20 = 174, 40 = 170, 70 = 193,
  100 = 212, because images can contain multiple persons.
- Proposed subset diversity summary: 55 sequence folders, poses represented by
  image counts sitting = 437, lying = 156, standing = 75; seasons summer = 491,
  fall = 62, winter = 47; cameras See3CAM = 473, GoPro = 92, Sony a57 = 35;
  scenes forest = 572, road = 15, valley = 13; weather clear = 509, rain = 91.
- Estimated proposed subset size from Hugging Face `Content-Length` metadata:
  292,958,727 bytes total, approximately 279.39 MiB. Since 20 selected images
  already exist locally, the additional download would be 283,389,216 bytes,
  approximately 270.26 MiB.
- Downloaded and verified the approved 600-image validation subset. The first
  serial attempt was interrupted after partial progress because it was too slow;
  the downloader was then updated to use parallel verified downloads with
  retries. Final verification: 600/600 manifest images present, RGB, expected
  dimensions, and matching byte sizes.
- Ran the YOLO validation grid on the 600-image subset using YOLO11n and YOLO11s
  at confidence thresholds 0.05, 0.10, and 0.25; all runs used IoU matching
  threshold 0.50, image size 960, CPU inference, person-class filtering, and
  one-to-one greedy IoU matching.
- Saved grid outputs under
  `outputs/yolo11_validation_grid/forestpersons_val_600_seed20261010/`,
  including `summary_metrics.csv`, `README.md`, per-run `metrics.json`,
  per-run `matches.csv`, comparison images, plots, and false-negative examples.
- YOLO11 validation grid summary on 600 images / 749 GT persons:
  - YOLO11n conf 0.05: recall 0.3645, precision 0.5220, FP/image 0.417,
    seconds/image 0.0535; recall by visibility 20 = 0.1494, 40 = 0.2118,
    70 = 0.3575, 100 = 0.6698.
  - YOLO11n conf 0.10: recall 0.3351, precision 0.6765, FP/image 0.200,
    seconds/image 0.0572; recall by visibility 20 = 0.1264, 40 = 0.2000,
    70 = 0.3161, 100 = 0.6321.
  - YOLO11n conf 0.25: recall 0.2603, precision 0.8058, FP/image 0.078,
    seconds/image 0.0522; recall by visibility 20 = 0.0517, 40 = 0.1294,
    70 = 0.2539, 100 = 0.5425.
  - YOLO11s conf 0.05: recall 0.4673, precision 0.5785, FP/image 0.425,
    seconds/image 0.0971; recall by visibility 20 = 0.1782, 40 = 0.3353,
    70 = 0.5181, 100 = 0.7642.
  - YOLO11s conf 0.10: recall 0.4326, precision 0.7431, FP/image 0.187,
    seconds/image 0.0979; recall by visibility 20 = 0.1379, 40 = 0.2941,
    70 = 0.4922, 100 = 0.7311.
  - YOLO11s conf 0.25: recall 0.3618, precision 0.8658, FP/image 0.070,
    seconds/image 0.0936; recall by visibility 20 = 0.0920, 40 = 0.2176,
    70 = 0.3886, 100 = 0.6745.
- Best recall in this grid was YOLO11s at confidence 0.05: overall recall
  0.4673 and precision 0.5785.
- Saved false-negative examples at
  `outputs/yolo11_validation_grid/forestpersons_val_600_seed20261010/false_negative_examples_contact_sheet.jpg`.
- Created isolated DINOv3 environment `.venv-dinov3` with
  `--system-site-packages` to reuse the existing Anaconda Torch installation,
  then installed `transformers`, `huggingface-hub`, `safetensors`, and
  `accelerate`.
- Verified DINOv3 environment imports:
  - Torch 2.9.0.
  - Transformers 5.19.0.
  - Hugging Face Hub 2.2.0.
  - Safetensors 0.8.0.
  - Apple MPS is available and built.
- Verified the DINOv3 model used by the existing `test_dinov3.py`
  (`facebook/dinov3-vits16-pretrain-lvd1689m`) loads successfully from the
  local Hugging Face cache in `.venv-dinov3`; no additional model download was
  required for this check. The existing working DINOv3 script was not modified.
- Prepared and approved a 400-image ForestPersons train subset manifest at
  `outputs/subsets/forestpersons_train_400_seed20261011_manifest_proposal.json`.
  Selection seed: 20261011. Target: 100 image-level samples per visibility
  level. Actual annotation counts are 20 = 114, 40 = 119, 70 = 131,
  100 = 160 because images can contain multiple persons.
- Downloaded and verified the approved 400-image train subset into
  `data/images/`, preserving official ForestPersons relative paths.
- Train subset download result:
  - Downloaded images: 400.
  - Verified images: 400.
  - Downloaded bytes: 196,234,816 bytes, approximately 187.14 MiB.
  - All files are RGB, match manifest dimensions, and match expected byte sizes.
- Verified the 400-image train subset against `data/annotations/train.json`:
  - Manifest images: 400.
  - Unique image files: 400.
  - Missing files: 0.
  - Bad dimensions or image modes: 0.
  - Images without train annotations: 0.
  - Files overlapping the 600-image validation manifest: 0.
  - Annotation visibility counts: 20 = 114, 40 = 119, 70 = 131, 100 = 160.
- Ran `PYTHONPATH=src .venv-yolo/bin/python -m pytest tests -q`: 5 tests
  passed.
- Implemented the first frozen-DINOv3 detector experiment without modifying
  `test_dinov3.py` or existing YOLO11 result folders.
- Added shared detection utilities in `src/forestpersons/detection.py` for
  IoU, one-to-one matching, metric summaries, and visual comparisons.
- Added `src/forestpersons/dinov3_detector.py` with:
  - DINOv3 ViT-S/16 model loading.
  - MPS/CPU device selection.
  - Short-side 672 resizing without cropping.
  - Patch-grid feature extraction.
  - Compressed feature-cache read/write helpers.
  - Center-patch GT assignment.
  - A lightweight objectness and box-regression head.
  - Confidence filtering and NMS decoding.
- Added DINOv3 detector scripts:
  - `scripts/benchmark_dinov3_features.py`.
  - `scripts/cache_dinov3_features.py`.
  - `scripts/train_dinov3_detector_head.py`.
  - `scripts/evaluate_dinov3_detector.py`.
- Ran corrected MPS-synchronized DINOv3 feature benchmark on 20 approved train
  images at short-side 672. Result: 0.455 seconds/image on average. Typical
  1920x1080 image becomes 1200x672, producing a 75 x 42 patch grid with
  feature shape 42 x 75 x 384. Benchmark saved to
  `outputs/dinov3_detector/benchmark_train20_short672_sync.json`.
- Cached frozen DINOv3 features for the approved 400-image train subset under
  `outputs/dinov3_detector/features/train_400_short672/`.
- Cached frozen DINOv3 features for the existing 600-image validation subset
  under `outputs/dinov3_detector/features/val_600_short672/`. Validation cache
  extraction summary: 600/600 extracted, 0 skipped, 269.71 seconds total,
  0.450 seconds/image.
- Trained only the lightweight DINOv3 detection head for 12 epochs on cached
  train features. The DINOv3 backbone remained frozen. Training output saved to
  `outputs/dinov3_detector/head_v1/`.
- DINOv3 head assignment/training details:
  - GT boxes are resized by the same image scale used for feature extraction.
  - Each GT person is assigned to the patch containing the resized box center.
  - Box targets are center offsets relative to the patch center plus log width
    and log height in patch-size units.
  - If multiple GT centers collide in one patch cell, the smaller-area box is
    kept; the 400-image train subset had 1 such collision.
  - Objectness loss: weighted binary cross entropy with logits.
  - Box loss: Smooth L1 on positive cells.
  - Total loss: objectness loss + 5.0 * box loss.
  - Final epoch loss: 0.3181.
- Evaluated DINOv3 head v1 on the same 600-image validation subset used for the
  YOLO11 baseline, with IoU 0.50, one-to-one matching, and no validation data
  used for training.
- DINOv3 head v1 threshold sweep on 600 images / 749 GT persons:
  - Conf 0.05: recall 0.8104, precision 0.0229, FP/image 43.227; recall by
    visibility 20 = 0.7069, 40 = 0.8176, 70 = 0.8031, 100 = 0.8962.
  - Conf 0.10: recall 0.7917, precision 0.0421, FP/image 22.462; recall by
    visibility 20 = 0.6609, 40 = 0.8000, 70 = 0.7876, 100 = 0.8962.
  - Conf 0.25: recall 0.7543, precision 0.0826, FP/image 10.460; recall by
    visibility 20 = 0.5977, 40 = 0.7412, 70 = 0.7617, 100 = 0.8868.
  - Conf 0.50: recall 0.6996, precision 0.1192, FP/image 6.453; recall by
    visibility 20 = 0.4770, 40 = 0.6588, 70 = 0.7409, 100 = 0.8774.
  - Conf 0.75: recall 0.6368, precision 0.1546, FP/image 4.348; recall by
    visibility 20 = 0.4023, 40 = 0.5588, 70 = 0.6891, 100 = 0.8443.
  - Conf 0.90: recall 0.4486, precision 0.1920, FP/image 2.357; recall by
    visibility 20 = 0.2241, 40 = 0.4412, 70 = 0.5233, 100 = 0.5708.
- Compared DINOv3 head v1 with the existing best YOLO11 baseline:
  - YOLO11s conf 0.05: recall 0.4673, precision 0.5785, FP/image 0.425,
    visibility-20 recall 0.1782.
  - DINOv3 head v1 conf 0.90: recall 0.4486, precision 0.1920, FP/image 2.357,
    visibility-20 recall 0.2241.
  - DINOv3 head v1 is not competitive overall because false positives are much
    higher, but it shows useful low-visibility signal in frozen DINOv3 features.
- Saved DINOv3 detector report at `outputs/dinov3_detector/README.md`, summary
  CSV at `outputs/dinov3_detector/head_v1_threshold_summary.csv`, plots under
  `outputs/dinov3_detector/plots/`, and visual comparisons under
  `outputs/dinov3_detector/eval_val600_head_v1_conf090/comparisons/`.
- Inspected head v1 architecture, target assignment, losses, NMS, and
  evaluation. The main geometry issue found was that v1 used one width-derived
  scale for both axes; future code now derives separate `scale_x` and `scale_y`
  from cached resized dimensions. This is a small rounding correction and does
  not modify existing head v1 artifacts.
- Added `scripts/analyze_dinov3_assignments.py` to inspect GT center-patch
  assignment.
- Assignment analysis for cached DINOv3 features:
  - Train 400 subset: 525 annotations, 1 collided patch cell, 2 annotations in
    the collided cell, 1 annotation lost by the one-target-per-cell rule.
    The collision involved two sitting annotations at 70% visibility.
  - Validation 600 subset: 749 annotations, 0 collided patch cells.
  - Median original bbox area increases with visibility in the train subset:
    visibility 20 = 9,306 px², 40 = 12,444 px², 70 = 15,600 px²,
    100 = 16,074 px². Small/occluded persons are smaller, but center-cell
    collisions are not a major failure source.
- Implemented DINOv3 head v2 as a separate experiment under
  `outputs/dinov3_detector/head_v2_grid_focal/`.
- Head v2 architecture:
  - Frozen DINOv3 ViT-S/16 cached patch features.
  - 1x1 projection from 384 channels to 160 channels.
  - Two 3x3 convolution blocks over the patch grid to use neighboring patch
    context.
  - 1x1 objectness and box-regression heads.
  - Sigmoid focal loss for objectness with alpha 0.75 and gamma 2.0.
  - Smooth L1 box loss on positive center-patch cells.
- Trained DINOv3 head v2 for 20 epochs on the same cached 400-image train
  subset, without fine-tuning the DINOv3 backbone. Final loss: 0.0509.
- Evaluated DINOv3 head v1 recheck and head v2 with the same 600-image
  validation subset, IoU 0.50, one-to-one matching, and cached-head-only timing.
- DINOv3 head v2 selected threshold results:
  - Conf 0.25: recall 0.5741, precision 0.1785, FP/image 3.298; recall by
    visibility 20 = 0.3218, 40 = 0.5176, 70 = 0.6477, 100 = 0.7594.
  - Conf 0.30: recall 0.4579, precision 0.2546, FP/image 1.673; recall by
    visibility 20 = 0.2299, 40 = 0.4294, 70 = 0.5233, 100 = 0.6179.
  - Conf 0.39: recall 0.2430, precision 0.4365, FP/image 0.392; recall by
    visibility 20 = 0.1034, 40 = 0.2353, 70 = 0.2746, 100 = 0.3349.
  - Conf 0.40: recall 0.2323, precision 0.4690, FP/image 0.328; recall by
    visibility 20 = 0.0920, 40 = 0.2176, 70 = 0.2642, 100 = 0.3255.
  - Conf 0.45: recall 0.1348, precision 0.6121, FP/image 0.107; recall by
    visibility 20 = 0.0287, 40 = 0.1176, 70 = 0.1813, 100 = 0.1792.
- Matched false-positive comparison near YOLO11s's 0.425 FP/image:
  - YOLO11s reference at conf 0.05: recall 0.4673, precision 0.5785,
    FP/image 0.425, visibility-20 recall 0.1782.
  - DINOv3 head v1 recheck at conf 0.97: recall 0.1175, precision 0.2914,
    FP/image 0.357, visibility-20 recall 0.0460.
  - DINOv3 head v2 at conf 0.39: recall 0.2430, precision 0.4365,
    FP/image 0.392, visibility-20 recall 0.1034.
- Head v2 improves substantially over head v1 at matched false-positive rates,
  but it still does not beat YOLO11s overall or at 20% visibility when FP/image
  is held near YOLO11s's operating point.
- Saved DINOv3 head v2 artifacts:
  - Checkpoint: `outputs/dinov3_detector/head_v2_grid_focal/dinov3_head.pt`.
  - Report: `outputs/dinov3_detector/head_v2_grid_focal/README.md`.
  - Threshold summary:
    `outputs/dinov3_detector/head_v2_grid_focal_threshold_summary.csv`.
  - v1/v2 comparison:
    `outputs/dinov3_detector/head_v1_recheck_v2_comparison.csv`.
  - Plots:
    `outputs/dinov3_detector/plots/head_v1_recheck_v2_recall_vs_fp.png` and
    `outputs/dinov3_detector/plots/head_v1_recheck_v2_recall20_vs_fp.png`.
  - Visual comparisons at v2 conf 0.39:
    `outputs/dinov3_detector/eval_val600_head_v2_grid_focal_conf039/comparisons/`.
- Audited the DINOv3 evaluation path before implementing head v3:
  - Confirmed train/validation manifest overlap remains 0 image files.
  - Confirmed evaluations use the same 600 validation images, IoU 0.50,
    one-to-one greedy matching, and NMS before matching.
  - Confirmed future DINOv3 target building and decoding use separate
    `scale_x` and `scale_y` from cached resized dimensions.
  - No significant evaluation bug was found that invalidates the rechecked
    v1/v2 comparisons.
- Implemented DINOv3 head v3 as an FCOS-inspired detector under
  `outputs/dinov3_detector/head_v3_fcos/`.
- Head v3 architecture:
  - Frozen DINOv3 ViT-S/16 cached patch features.
  - 1x1 projection from 384 channels to 160 channels.
  - Two 3x3 convolution blocks over the patch grid.
  - Classification/objectness branch.
  - Box branch predicting left/top/right/bottom distances from each patch
    center.
  - Centerness branch.
- Head v3 assignment:
  - All patch centers inside a GT box and inside a center-sampling region are
    positive.
  - If a small GT box has no patch center inside, the nearest center patch is
    forced positive.
  - If multiple GT boxes compete for a patch, the smaller-area box wins.
  - Train target stats: 525 annotations, 4,140 positive cells, 10.35 positive
    cells/image, 0 center fallbacks, 16 multi-GT overwrites.
- Trained DINOv3 head v3 for 20 epochs on the same cached 400-image train
  subset, without fine-tuning the DINOv3 backbone. Final loss: 0.6459; final
  box loss: 0.0241.
- DINOv3 head v3 selected threshold results on 600 validation images / 749 GT:
  - Conf 0.45: recall 0.7864, precision 0.2349, FP/image 3.197; recall by
    visibility 20 = 0.5977, 40 = 0.7529, 70 = 0.8135, 100 = 0.9481.
  - Conf 0.50: recall 0.7637, precision 0.3555, FP/image 1.728; recall by
    visibility 20 = 0.5460, 40 = 0.7118, 70 = 0.8031, 100 = 0.9481.
  - Conf 0.60: recall 0.6702, precision 0.5955, FP/image 0.568; recall by
    visibility 20 = 0.4195, 40 = 0.5588, 70 = 0.7306, 100 = 0.9245.
  - Conf 0.62: recall 0.6395, precision 0.6447, FP/image 0.440; recall by
    visibility 20 = 0.3678, 40 = 0.5235, 70 = 0.6995, 100 = 0.9009.
  - Conf 0.64: recall 0.5995, precision 0.6887, FP/image 0.338; recall by
    visibility 20 = 0.3161, 40 = 0.4824, 70 = 0.6684, 100 = 0.8726.
- Matched false-positive comparison near YOLO11s's 0.425 FP/image:
  - YOLO11s reference at conf 0.05: recall 0.4673, precision 0.5785,
    FP/image 0.425, visibility-20 recall 0.1782.
  - DINOv3 head v1 recheck at conf 0.97: recall 0.1175, precision 0.2914,
    FP/image 0.357, visibility-20 recall 0.0460.
  - DINOv3 head v2 at conf 0.39: recall 0.2430, precision 0.4365,
    FP/image 0.392, visibility-20 recall 0.1034.
  - DINOv3 head v3 at conf 0.62: recall 0.6395, precision 0.6447,
    FP/image 0.440, visibility-20 recall 0.3678.
- Head v3 improves over v2 and also beats the current YOLO11s baseline at the
  closest matched-FP operating point on this 600-image validation subset.
- Head v3 failure patterns at conf 0.62:
  - False negatives by visibility: 20 = 110, 40 = 81, 70 = 58, 100 = 21.
  - Worst false-negative images often contain multiple people; the head may
    detect one instance but miss nearby additional people.
  - False positives are often near person-like vegetation/body-part patterns or
    around the true person but not localized tightly enough for IoU 0.50.
- Saved DINOv3 head v3 artifacts:
  - Checkpoint: `outputs/dinov3_detector/head_v3_fcos/dinov3_head.pt`.
  - Report: `outputs/dinov3_detector/head_v3_fcos/README.md`.
  - Threshold summary:
    `outputs/dinov3_detector/head_v3_fcos_threshold_summary.csv`.
  - v1/v2/v3 comparison:
    `outputs/dinov3_detector/head_v1_v2_v3_comparison.csv`.
  - Plots:
    `outputs/dinov3_detector/plots/head_v1_v2_v3_recall_vs_fp.png`,
    `outputs/dinov3_detector/plots/head_v1_v2_v3_recall20_vs_fp.png`, and
    `outputs/dinov3_detector/plots/head_v1_v2_v3_precision_recall.png`.
  - Error analysis:
    `outputs/dinov3_detector/error_analysis_head_v3_fcos_conf062/`.
  - Visual comparisons:
    `outputs/dinov3_detector/eval_val600_head_v3_fcos_conf062/comparisons/`.
- Prepared a proposed 5,000-image ForestPersons train subset manifest at
  `outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json`.
  This manifest preserves all previous 400 train images and has zero overlap
  with the 600-image validation subset.
- Proposed 5,000-image train subset selection:
  - Seed: 20261012.
  - Target image counts: 1,250 images each for visibility 20, 40, 70, and 100.
  - Actual annotation counts: visibility 20 = 1,423, 40 = 1,440,
    70 = 1,595, 100 = 1,957.
  - Pose image counts: sitting = 3,086, lying = 1,553, standing = 909.
  - Season image counts: summer = 4,203, fall = 435, winter = 362.
  - Camera image counts: See3CAM = 4,147, GoPro = 665,
    Sony a57 (24-70) = 188.
  - Place image counts: forest = 4,572, valley = 417, road = 11.
  - Weather image counts: clear = 4,383, rain = 617.
  - Sequence folders represented: 258.
- Estimated 5,000-image train subset storage before download:
  - Total selected image bytes from Hugging Face Content-Length metadata:
    2,417,548,434 bytes, approximately 2,305.55 MiB / 2.25 GiB.
  - Already local: 400 images, 196,234,816 bytes.
  - Additional image download required: 2,221,313,618 bytes,
    approximately 2,118.41 MiB / 2.07 GiB.
  - Estimated DINOv3 feature cache size at short-side 672:
    12,254,054,400 raw feature bytes, approximately 11.41 GiB.
- Added new preparation scripts:
  - `scripts/create_forestpersons_train_subset.py` for reproducible train
    subset manifests.
  - `scripts/update_manifest_hf_sizes.py` for parallel Hugging Face
    Content-Length metadata collection with normal SSL verification.
  - `scripts/download_forestpersons_subset_verified.py` for future subset
    downloads with normal SSL verification and RGB/dimension/byte checks.
- After user approval, downloaded and verified the approved 5,000-image train
  subset into `data/images/` without downloading the full dataset.
  - Downloaded new images: 4,600.
  - Already local images reused: 400.
  - Verified images: 5,000.
  - Additional bytes written: 2,221,313,618 bytes, approximately 2,118.41 MiB.
  - Total selected subset image bytes: 2,417,548,434 bytes, approximately
    2,305.55 MiB / 2.25 GiB.
- Reused the existing 400 cached DINOv3 feature files and extracted frozen
  DINOv3 ViT-S/16 features for the remaining 4,600 training images at
  short-side 672.
  - Feature cache root:
    `outputs/dinov3_detector/features/train_5000_seed20261012_short672/`.
  - Cached feature files: 5,000.
  - Missing feature files after extraction: 0.
  - Extraction device: MPS.
  - New extraction time: 2,102.48 seconds total, 0.457 seconds/image.
  - Feature cache disk usage: approximately 11 GiB.
- Trained a new DINOv3 FCOS-style detection head from scratch on the 5,000-image
  train subset, preserving the 400-image v3 checkpoint and all YOLO11 results.
  - Output directory:
    `outputs/dinov3_detector/head_v3_fcos_train5000_seed20261012/`.
  - Checkpoint: `dinov3_head.pt`.
  - Backbone: frozen `facebook/dinov3-vits16-pretrain-lvd1689m`.
  - Head architecture: same v3 FCOS-style head as the 400-image experiment.
  - Epochs: 20.
  - Learning rate: 0.0003.
  - Weight decay: 0.0001.
  - Seed: 20261012.
  - Final loss: 0.6321.
  - Final objectness loss: 0.00065.
  - Final box loss: 0.01827.
  - Final centerness loss: 0.59495.
  - Positive cells per epoch: 50,600.
  - Assignment collisions: 2.
  - Center fallbacks: 7.
  - Multi-GT overwrites: 121.
- Verified the 5,000-image train manifest and the 600-image validation manifest
  have zero overlapping image files.
- Evaluated the 5,000-image DINOv3 FCOS head on the same 600-image validation
  subset, using the same IoU 0.50, NMS 0.50, one-to-one matching protocol as
  the previous DINOv3 and YOLO11 comparisons.
- DINOv3 FCOS head trained on 5,000 images, selected threshold results on
  600 validation images / 749 GT persons:
  - Conf 0.50: recall 0.8331, precision 0.4883, FP/image 1.090; recall by
    visibility 20 = 0.6667, 40 = 0.7882, 70 = 0.8912, 100 = 0.9528.
  - Conf 0.55: recall 0.8198, precision 0.6158, FP/image 0.638; recall by
    visibility 20 = 0.6437, 40 = 0.7706, 70 = 0.8808, 100 = 0.9481.
  - Conf 0.60: recall 0.7784, precision 0.7127, FP/image 0.392; recall by
    visibility 20 = 0.5632, 40 = 0.7235, 70 = 0.8601, 100 = 0.9245.
  - Conf 0.62: recall 0.7570, precision 0.7580, FP/image 0.302; recall by
    visibility 20 = 0.5345, 40 = 0.6882, 70 = 0.8394, 100 = 0.9198.
  - Conf 0.64: recall 0.7316, precision 0.7908, FP/image 0.242; recall by
    visibility 20 = 0.4885, 40 = 0.6647, 70 = 0.8031, 100 = 0.9198.
  - Conf 0.66: recall 0.7156, precision 0.8221, FP/image 0.193; recall by
    visibility 20 = 0.4828, 40 = 0.6471, 70 = 0.7876, 100 = 0.8962.
- Matched false-positive comparison near YOLO11s's 0.425 FP/image:
  - YOLO11s pretrained at conf 0.05: recall 0.4673, precision 0.5785,
    FP/image 0.425, visibility-20 recall 0.1782.
  - DINOv3 FCOS v3 trained on 400 images at conf 0.62: recall 0.6395,
    precision 0.6447, FP/image 0.440, visibility-20 recall 0.3678.
  - DINOv3 FCOS v3 trained on 5,000 images at conf 0.60: recall 0.7784,
    precision 0.7127, FP/image 0.392, visibility-20 recall 0.5632.
- The 5,000-image DINOv3 head improves over the 400-image DINOv3 v3 head on
  this selected validation subset. The improvement is visible overall and at
  20% visibility, while using a slightly lower FP/image operating point than
  YOLO11s.
- DINOv3 5,000-image error analysis at conf 0.60:
  - False negatives by visibility: 20 = 76, 40 = 47, 70 = 27, 100 = 16.
  - False positives by nearest GT visibility: 20 = 74, 40 = 55, 70 = 58,
    100 = 48.
  - Remaining hard cases include very low-visibility people, winter scenes,
    images with multiple nearby people, and predictions near the true person
    that fail the IoU 0.50 localization threshold.
- Saved 5,000-image DINOv3 artifacts:
  - Experiment report:
    `outputs/dinov3_detector/head_v3_fcos_train5000_seed20261012/README.md`.
  - Checkpoint:
    `outputs/dinov3_detector/head_v3_fcos_train5000_seed20261012/dinov3_head.pt`.
  - Training history:
    `outputs/dinov3_detector/head_v3_fcos_train5000_seed20261012/train_history.json`.
  - Full threshold comparison:
    `outputs/dinov3_detector/head_v3_400_vs_5000_yolo11s_comparison.csv`.
  - Matched-FP comparison:
    `outputs/dinov3_detector/head_v3_400_vs_5000_yolo11s_matched_fp.csv`.
  - Plots:
    `outputs/dinov3_detector/plots/head_v3_400_vs_5000_precision_recall.png`,
    `outputs/dinov3_detector/plots/head_v3_400_vs_5000_recall_vs_fp.png`,
    and
    `outputs/dinov3_detector/plots/head_v3_400_vs_5000_recall20_vs_fp.png`.
  - Visual comparisons:
    `outputs/dinov3_detector/eval_val600_head_v3_fcos_train5000_conf060/comparisons/`.
  - Error analysis:
    `outputs/dinov3_detector/error_analysis_head_v3_fcos_train5000_conf060/`.
- Full-train scaling estimates based on the measured 5,000-image subset:
  - Full ForestPersons train split: 67,686 images.
  - Estimated full train image storage: approximately 32.73 GB / 30.48 GiB.
  - Estimated remaining train image download after the 5,000-image subset:
    approximately 30.31 GB / 28.23 GiB.
  - Estimated full train feature cache at short-side 672: approximately
    165.89 GB / 154.49 GiB.
  - Estimated remaining feature cache after the 5,000-image subset:
    approximately 153.63 GB / 143.08 GiB.
  - Estimated full train feature extraction time at the measured
    0.457 seconds/image MPS speed: approximately 8.59 hours from scratch, or
    7.96 additional hours for the remaining 62,686 train images.
  - Estimated full validation feature extraction time for 18,243 validation
    images at the same speed: approximately 2.32 hours, excluding image
    download time.
  - Head-only validation evaluation is fast once features are cached:
    0.00714 seconds/image for the 5,000-image head at conf 0.60 on CPU.
- Ran `PYTHONPATH=src .venv-dinov3/bin/python -m py_compile
  src/forestpersons/*.py scripts/*.py`: passed.
- Ran `PYTHONPATH=src .venv-yolo/bin/python -m pytest tests -q`: 5 tests
  passed.
- Began the controlled YOLO11s fine-tuning phase for comparison against the
  5,000-image frozen-DINOv3 FCOS detector.
- Re-read `AGENTS.md`, `PROGRESS.md`, and
  `outputs/dinov3_detector/head_v3_fcos_train5000_seed20261012/README.md`.
- Verified the YOLO environment:
  - Ultralytics 8.4.175.
  - Torch 2.9.0.
  - Apple MPS is built and available.
  - `models/yolo11s.pt` loads successfully.
- Added `scripts/prepare_yolo_forestpersons.py` to convert approved
  ForestPersons subsets to Ultralytics YOLO detection format.
  - All visibility-labeled ForestPersons person categories are mapped to one
    class: `person`.
  - Visibility and pose metadata are preserved in sidecar CSV files for custom
    evaluation.
  - COCO xywh boxes are clipped to image bounds and converted to normalized
    YOLO center-x, center-y, width, height.
  - Images are symlinked rather than copied, avoiding another multi-GB image
    tree.
- Added `tests/test_yolo_conversion.py` for YOLO bbox normalization and
  clipping behavior.
- Prepared the YOLO training dataset at
  `outputs/yolo11_finetune/forestpersons_yolo_dataset/`.
  - Dataset YAML:
    `outputs/yolo11_finetune/forestpersons_yolo_dataset/forestpersons_yolo.yaml`.
  - Train images: 5,000.
  - Train label files: 5,000.
  - Train visibility-labeled person boxes: 6,431.
  - Validation images: 600.
  - Validation label files: 600.
  - Validation visibility-labeled person boxes: 749.
  - Train/validation overlap: 0 image files.
  - Boxes clipped or dropped by conversion: 0.
  - Validation annotations skipped without visibility level: 1 `unknown_0`
    annotation. This was excluded to match the DINOv3/custom evaluation
    protocol, which evaluates visibility-labeled persons.
  - YOLO dataset directory size: approximately 25 MB because image files are
    symlinks to `data/images/`.
- Ran a YOLO11s smoke-training test on a 64-image train / 64-image validation
  file-list subset.
  - Command used `models/yolo11s.pt`, image size 640, batch size 8, 1 epoch,
    device `mps`, seed 20261012, deterministic mode, and workers 0.
  - Hardware reported by Ultralytics: Apple M4 with MPS.
  - Reported train memory: about 4.45 GB.
  - Wall time: 39 seconds.
  - The run completed and wrote `best.pt` and `last.pt`.
  - Because the smoke command used a relative `project=` path, Ultralytics
    placed the output under
    `runs/detect/outputs/yolo11_finetune/smoke_runs/yolo11s_train5000_smoke64/`.
    The full run should use an absolute project path to keep outputs directly
    under `outputs/yolo11_finetune/train_runs/`.
- Added YOLO fine-tuning preparation notes and the proposed full training
  command to `outputs/yolo11_finetune/README.md`.
- Estimated full YOLO11s fine-tuning requirements before starting the long run:
  - Proposed configuration: 50 epochs, image size 640, batch size 8, MPS,
    seed 20261012.
  - Runtime estimate from the smoke run: several hours; roughly 8-20 hours is
    plausible because the smoke subset is too small for precise extrapolation.
  - Additional disk estimate: under roughly 1 GB for checkpoints, logs, plots,
    label caches, and validation outputs when periodic checkpoint saving is not
    enabled.
- Ran the full 5,000-image YOLO11s fine-tuning experiment after user
  confirmation.
  - Training data: exactly the 5,000-image ForestPersons train manifest used
    by the DINOv3 FCOS 5k experiment.
  - Validation data: the same 600-image ForestPersons validation manifest used
    by the DINOv3 and pretrained YOLO11s comparisons.
  - Configuration: `models/yolo11s.pt`, 1 `person` class, image size 640,
    batch size 8, device `mps`, workers 0, seed 20261012, deterministic mode.
  - The run completed validation through epoch 47. It was intentionally stopped
    during epoch 48 at the user's request (`ok 47 enough`), so epoch 48 is not
    treated as a completed result.
  - Completed epoch 47 elapsed time reported by Ultralytics:
    28,510.1 seconds, about 7.92 hours. The interrupted partial epoch 48 added
    a few more minutes.
  - MPS memory during training was stable at about 4.4-4.5 GB.
  - Best built-in validation checkpoints:
    - Best `mAP50`: epoch 44, 0.8965.
    - Best `mAP50-95`: epoch 46, 0.55849.
    - Best built-in recall: epoch 37, 0.86515.
  - Saved checkpoints:
    `outputs/yolo11_finetune/train_runs/yolo11s_forestpersons_train5000_seed20261012_img640_b8_e50/weights/best.pt`
    and `last.pt`.
- Evaluated the fine-tuned YOLO11s `best.pt` checkpoint with the existing
  custom ForestPersons protocol: 600 validation images, 749 visibility-labeled
  person GT boxes, IoU >= 0.50, one-to-one greedy matching, person-only
  predictions, and visibility-specific recall.
  - Evaluation used image size 640 and MPS inference.
  - Threshold sweep: 0.01, 0.025, 0.05, 0.075, 0.10, 0.15, 0.20, 0.25, 0.30,
    0.40, 0.50, 0.60, 0.70.
  - Closest measured point to the old 0.425 FP/image target was confidence
    0.025:
    - Recall: 91.46%.
    - Precision: 69.76%.
    - FP/image: 0.495.
    - False positives: 297.
    - False negatives: 64.
    - Recall by visibility: 20 = 78.16%, 40 = 90.00%,
      70 = 97.93%, 100 = 97.64%.
    - Inference time: about 0.0228 seconds/image on MPS, including per-image
      Ultralytics overhead.
  - A lower-FP operating point at confidence 0.05 achieved:
    - Recall: 90.39%.
    - Precision: 76.50%.
    - FP/image: 0.347.
    - Recall by visibility: 20 = 77.01%, 40 = 87.65%,
      70 = 97.41%, 100 = 97.17%.
  - At comparable FP/image, fine-tuned YOLO11s is now the strongest detector on
    the current selected 600-image validation subset.
    - Pretrained YOLO11s at confidence 0.05: recall 46.73%, precision 57.85%,
      FP/image 0.425, recall@20 17.82%.
    - DINOv3 FCOS 5k at confidence 0.60: recall 77.84%, precision 71.27%,
      FP/image 0.392, recall@20 56.32%.
    - Fine-tuned YOLO11s at confidence 0.025: recall 91.46%, precision 69.76%,
      FP/image 0.495, recall@20 78.16%.
    - Fine-tuned YOLO11s at confidence 0.05 also beats DINOv3 FCOS 5k while
      using fewer FP/image than DINOv3: recall 90.39%, precision 76.50%,
      FP/image 0.347, recall@20 77.01%.
  - Saved evaluation outputs:
    - `outputs/yolo11_finetune/eval_val600_best_epoch47_grid/`
    - `outputs/yolo11_finetune/summary_epoch47_best/yolo11s_finetuned_threshold_summary.csv`
    - `outputs/yolo11_finetune/summary_epoch47_best/model_comparison_all_thresholds.csv`
    - `outputs/yolo11_finetune/summary_epoch47_best/model_comparison_matched_fp.csv`
    - `outputs/yolo11_finetune/summary_epoch47_best/plots/`
- Added `scripts/summarize_yolo11_finetune.py` to aggregate YOLO fine-tuning
  sweep metrics and generate recall-vs-FP, recall@20-vs-FP, and
  precision-recall plots.
- Ran `PYTHONPATH=src .venv-yolo/bin/python -m pytest tests -q`: 8 tests
  passed.
- Ran `PYTHONPATH=src .venv-yolo/bin/python -m py_compile
  src/forestpersons/*.py scripts/*.py tests/*.py`: passed.

## Annotation Analysis

- Split counts:
  - Train: 67,686 images, 145,816 annotations.
  - Validation: 18,243 images, 37,395 annotations.
  - Test: 10,553 images, 20,867 annotations.
- Categories: 13 categories, all with `supercategory` set to `person`.
  Category names encode pose and visibility, e.g. `standing_100`,
  `sitting_70`, `lying_40`; category 13 is `unknown_0`.
- Visibility levels observed:
  - Train: 20 = 12,326; 40 = 14,708; 70 = 27,259; 100 = 91,523.
  - Validation: 20 = 3,303; 40 = 4,376; 70 = 7,945; 100 = 21,770.
  - Test: 20 = 1,946; 40 = 2,454; 70 = 4,499; 100 = 11,968.
- Poses observed:
  - Train: lying = 19,255; sitting = 43,069; standing = 83,492.
  - Validation: lying = 3,956; sitting = 8,983; standing = 24,456.
  - Test: lying = 2,733; sitting = 8,518; standing = 9,616.
- Bounding boxes:
  - All boxes have positive width and height.
  - All boxes are within their image dimensions.
  - All annotation `area` values match `bbox_width * bbox_height`.
- Images without annotations:
  - Train: 13.
  - Validation: 0.
  - Test: 7.
- Validation produced zero loader warnings for all three official split files.

## Blockers

- Only approved ForestPersons subsets have been downloaded: the 600-image
  validation subset and the 5,000-image train subset, which includes the
  original 400-image train subset. The full image dataset has not been
  downloaded.
- The base Anaconda environment still does not expose `transformers`,
  `datasets`, or `huggingface_hub`. Ultralytics is available only in the
  isolated `.venv-yolo` environment. DINOv3 dependencies are available only in
  `.venv-dinov3`, which reuses Anaconda Torch through `--system-site-packages`.
- Ground-truth visualization was first validated on the 32-image subset; later
  YOLO11 and DINOv3 visual comparisons were generated on the 600-image
  validation subset.
- YOLO11n metrics are smoke-test results only; the subset is small and balanced
  by target visibility, not representative of the full validation distribution.
- Per-visibility precision is approximate because predictions do not have
  visibility labels; unmatched predictions are assigned to the nearest
  ground-truth visibility in the same image for group FP accounting. Recall by
  visibility is the primary metric for this phase.
- The 600-image validation subset is more scientifically useful than the
  32-image smoke test, but it is still a subset and intentionally visibility-
  stratified rather than a full validation benchmark.
- Inference timings were measured on CPU and include per-image Ultralytics
  prediction overhead; they are useful for local comparison, not deployment
  timing.
- DINOv3 head v3 is currently the strongest DINOv3 detector and outperforms the
  pretrained YOLO11s baseline at the closest matched-FP operating point on the
  current 600-image validation subset. The 5,000-image version improves further
  but still needs confirmation on larger and less hand-balanced validation
  subsets.
- DINOv3 head inference timings reported in this phase are cached-head-only
  timings. End-to-end DINOv3 detector timing should include feature extraction,
  which benchmarked at about 0.455 seconds/image on MPS at short-side 672.
- The 5,000-image training script did not write precise total wall-clock
  training time. Future training scripts should record start/end timestamps and
  per-epoch wall time.
- The current comparison still uses a selected 600-image, visibility-stratified
  validation subset, not the official full ForestPersons validation benchmark.
- The first YOLO11s fine-tuning run was intentionally stopped during epoch 48.
  Completed epoch 47 and the saved `best.pt` checkpoint are valid for
  comparison, but the nominal 50-epoch run was not fully completed.
- YOLO11s fine-tuning and YOLO11s evaluation used image size 640. Earlier
  pretrained YOLO11s reference metrics used the existing protocol and should be
  interpreted as a reference baseline, not a fully optimized pretrained
  threshold/resolution search.
- Fine-tuned YOLO11s now outperforms frozen-DINOv3 FCOS on the current selected
  600-image validation subset, but this is still not the official full
  ForestPersons validation benchmark.

## Next Steps

1. Treat fine-tuned YOLO11s on the 5,000-image subset as the strongest current
   detector on the selected 600-image validation subset.
2. Use confidence 0.05 as a practical low-FP YOLO11s operating point and
   confidence 0.025 as the high-recall point closest to the previous
   0.425 FP/image comparison target.
3. Create a separate train-only development split for threshold/model selection
   so the 600-image validation subset remains a cleaner comparison set.
4. Evaluate fine-tuned YOLO11s and DINOv3 FCOS on a larger, less hand-balanced
   validation subset, then eventually the full 18,243-image ForestPersons
   validation split.
5. For DINOv3, prioritize architecture/hard-negative improvements only if the
   research goal requires frozen-backbone dense representations to compete with
   end-to-end fine-tuned YOLO; otherwise prioritize YOLO11s full-dataset
   fine-tuning as the practical detection baseline.

## 2026-10-11 — ForestPersons Evaluation Framework

Implemented a reusable evaluation layer before starting any new baseline
training.

Files added:

- `src/forestpersons/evaluation.py`
  - Local COCO-style one-class detection metrics:
    - AP averaged over IoU thresholds 0.50:0.95.
    - AP50.
    - AP75.
    - AR averaged over IoU thresholds with documented `maxDets = [1, 10, 100]`.
  - COCO result formatting using `[x, y, width, height]` boxes and a single
    `person` category ID.
  - Existing custom SAR metrics preserved:
    - Recall at explicit IoU threshold, default 0.50.
    - Precision.
    - False positives per image.
    - Recall by visibility level.
  - Confidence-threshold sweeps and matched FP/image budget selection.
  - Maximum recall is defined separately from COCO AR as the highest custom
    recall over the evaluated confidence thresholds at a stated IoU threshold.

- `scripts/evaluate_forestpersons_framework.py`
  - Unified local evaluator for existing YOLO and cached DINOv3 detector
    checkpoints.
  - Writes `summary.json`, `coco_results.json`, `confidence_sweep.csv`, and
    optional visual comparisons.
  - Keeps pilot-subset results explicitly labeled as non-official unless the
    manifest contains the complete official split.

- `tests/test_detection_evaluation.py`
  - Covers IoU behavior, duplicate detections, empty predictions, multiple
    people per image, COCO result formatting, COCO-style matching, and matched
    FP-budget selection.

Files modified:

- `src/forestpersons/__init__.py`
  - Exposes the new evaluation dataclasses and metric helpers.

Dependency finding:

- `pycocotools` is not installed in `.venv-yolo`.
- A small local COCO-style equivalent was implemented instead of installing new
  packages. This avoids changing the environment and keeps the smoke test
  reproducible on the current Mac setup.

Automated tests:

- Command:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src $LOGXY_ARTIFACT_ROOT/.venv-yolo/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
- Result: 15 passed.

Smoke tests:

- YOLO11s fine-tuned checkpoint:
  - Checkpoint:
    `outputs/yolo11_finetune/train_runs/yolo11s_forestpersons_train5000_seed20261012_img640_b8_e50/weights/best.pt`
  - Images: first 30 images from
    `outputs/subsets/forestpersons_val_600_seed20261010_manifest.json`
  - Ground-truth annotations: 33.
  - Device: CPU.
  - Image size: 640.
  - Prediction minimum confidence: 0.001.
  - NMS IoU: 0.50.
  - Custom matching IoU: 0.50.
  - COCO-style pilot metrics:
    - AP: 0.3890.
    - AP50: 0.6811.
    - AP75: 0.3970.
    - AR @ maxDets 100: 0.5424.
  - Best row under FP/image <= 0.425:
    - Confidence: 0.25.
    - Recall: 0.6364.
    - Precision: 0.6364.
    - FP/image: 0.4000.
  - Output directory:
    `outputs/evaluation_framework/smoke_yolo11s_finetuned_val30/`

- Frozen DINOv3 ViT-S/16 + FCOS trained on 5,000 images:
  - Checkpoint:
    `outputs/dinov3_detector/head_v3_fcos_train5000_seed20261012/dinov3_head.pt`
  - Feature cache:
    `outputs/dinov3_detector/features/val_600_short672`
  - Images: same first 30 validation-manifest images.
  - Ground-truth annotations: 33.
  - Device: CPU, cached-head-only inference.
  - Prediction minimum confidence: 0.001.
  - NMS IoU: 0.50.
  - Custom matching IoU: 0.50.
  - COCO-style pilot metrics:
    - AP: 0.1988.
    - AP50: 0.5352.
    - AP75: 0.0317.
    - AR @ maxDets 100: 0.3455.
  - Best row under FP/image <= 0.425 among the tested thresholds:
    - Confidence: 0.70.
    - Recall: 0.3939.
    - Precision: 0.7647.
    - FP/image: 0.1333.
  - Output directory:
    `outputs/evaluation_framework/smoke_dinov3_fcos5k_val30/`

Important limitation:

- The smoke-test subset contains only the first 30 images from the selected
  validation manifest and all 33 annotations in this small slice are 20%
  visibility. These numbers verify the evaluator plumbing, output format, and
  model integration only. They are not official ForestPersons benchmark scores
  and should not be used for scientific conclusions.

Recommended next action:

1. Run the new framework on the full existing 600-image validation subset for
   fine-tuned YOLO11s and DINOv3 FCOS, then compare those numbers with the
   previous custom evaluator outputs.
2. After confirming consistency, prepare the full validation-set image download
   and use this evaluator for official-style AP/AR on all 18,243 validation
   images.

## 2026-10-11 — 600-Image Pilot Evaluation With COCOeval Verification

Validated the new ForestPersons evaluation framework on the complete existing
600-image validation subset. No new images were downloaded, no training was
started, no checkpoints were modified, and the official test split was not
evaluated.

Dependency update:

- Installed `pycocotools==2.0.11` into `.venv-yolo`.
- Installed `pycocotools==2.0.11` into `.venv-dinov3`.
- The local COCO-style evaluator was compared against official
  `pycocotools.cocoeval.COCOeval` on the same predictions and ground truth.
  For both 600-image model outputs, local AP/AP50/AP75/AR@1/AR@10/AR@100
  matched pycocotools exactly.

Evaluation settings:

- Dataset: selected 600-image ForestPersons validation subset, not the full
  official validation split.
- Manifest:
  `outputs/subsets/forestpersons_val_600_seed20261010_manifest.json`
- Images evaluated: 600.
- Ground-truth person annotations evaluated: 749.
- COCO category mapping: all ForestPersons visibility/pose categories mapped
  to one `person` category with ID 1.
- COCO metrics:
  - AP over IoU thresholds 0.50:0.95.
  - AP50.
  - AP75.
  - AR@1, AR@10, AR@100.
- Custom metrics:
  - One-to-one greedy matching at IoU 0.50.
  - Recall, precision, false positives per image.
  - Recall by visibility level.
  - Confidence-threshold sweeps.
  - Matched FP/image budgets: 0.392, 0.425, and 0.500.
- Maximum recall definition:
  - Highest custom recall at IoU 0.50 over the evaluated confidence-threshold
    sweep, without a false-positive constraint.
  - This is separate from COCO AR.

Model settings:

- Fine-tuned YOLO11s:
  - Checkpoint:
    `outputs/yolo11_finetune/train_runs/yolo11s_forestpersons_train5000_seed20261012_img640_b8_e50/weights/best.pt`
  - Input size: `imgsz=640`.
  - Device for pilot evaluation: CPU.
  - Minimum prediction confidence collected before sweep: 0.001.
  - NMS IoU: 0.50.

- Frozen DINOv3 ViT-S/16 + FCOS, trained on 5,000 images:
  - Checkpoint:
    `outputs/dinov3_detector/head_v3_fcos_train5000_seed20261012/dinov3_head.pt`
  - Feature cache:
    `outputs/dinov3_detector/features/val_600_short672`
  - Preprocessing: cached DINOv3 features from short-side 672 resizing.
  - Device for pilot evaluation: CPU, cached-head-only inference.
  - Minimum prediction confidence collected before sweep: 0.001.
  - NMS IoU: 0.50.

600-image pilot comparison:

| Model | AP | AP50 | AP75 | AR@1 | AR@10 | AR@100 | Operating conf | Recall@0.50 | Precision | FP/image | R@20 | R@40 | R@70 | R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s fine-tuned 5k | 0.5541 | 0.8941 | 0.5687 | 0.4869 | 0.6336 | 0.6339 | 0.05 | 0.9039 | 0.7650 | 0.3467 | 0.7701 | 0.8765 | 0.9741 | 0.9717 |
| DINOv3 FCOS 5k | 0.3113 | 0.7564 | 0.1738 | 0.3103 | 0.4250 | 0.4368 | 0.60 | 0.7784 | 0.7127 | 0.3917 | 0.5632 | 0.7235 | 0.8601 | 0.9245 |

Matched FP/image budget around 0.425:

| Model | Selected conf | Recall@0.50 | Precision | FP/image |
| --- | ---: | ---: | ---: | ---: |
| YOLO11s fine-tuned 5k | 0.05 | 0.9039 | 0.7650 | 0.3467 |
| DINOv3 FCOS 5k | 0.60 | 0.7784 | 0.7127 | 0.3917 |

Maximum recall over evaluated thresholds:

| Model | Threshold | Max recall@0.50 | FP/image |
| --- | ---: | ---: | ---: |
| YOLO11s fine-tuned 5k | 0.001 | 0.9519 | 3.1817 |
| DINOv3 FCOS 5k | 0.001 | 0.9159 | 75.6683 |

Comparison with previous 600-image custom metrics:

- YOLO11s fine-tuned at confidence 0.05:
  - Recall, precision, FP/image, and all visibility-level recalls matched the
    previous evaluator exactly.
- YOLO11s fine-tuned at confidence 0.025:
  - Recall, precision, FP/image, and all visibility-level recalls matched the
    previous evaluator exactly.
- DINOv3 FCOS 5k at confidence 0.60:
  - Recall, precision, FP/image, and all visibility-level recalls matched the
    previous evaluator exactly.

Output files:

- `outputs/evaluation_framework/val600_yolo11s_finetuned/summary.json`
- `outputs/evaluation_framework/val600_yolo11s_finetuned/coco_results.json`
- `outputs/evaluation_framework/val600_yolo11s_finetuned/confidence_sweep.csv`
- `outputs/evaluation_framework/val600_dinov3_fcos5k/summary.json`
- `outputs/evaluation_framework/val600_dinov3_fcos5k/coco_results.json`
- `outputs/evaluation_framework/val600_dinov3_fcos5k/confidence_sweep.csv`
- `outputs/evaluation_framework/val600_comparison/val600_side_by_side.csv`
- `outputs/evaluation_framework/val600_comparison/val600_side_by_side.json`

Automated tests:

- Command:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src $LOGXY_ARTIFACT_ROOT/.venv-yolo/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
- Result: 16 passed.

Limitations:

- These remain pilot results on a selected, visibility-stratified 600-image
  validation subset. They are not official ForestPersons benchmark scores.
- The official ForestPersons test split was not evaluated.
- Fine-tuned YOLO11s has been trained end-to-end on 5,000 ForestPersons images;
  DINOv3 FCOS uses a frozen DINOv3 backbone and only trains the lightweight
  detection head. The comparison is useful but the training regimes differ.
- DINOv3 timing here is cached-head-only. End-to-end DINOv3 timing must include
  feature extraction.

Recommended next action:

1. Download and verify the complete official ForestPersons validation images
   only, then run this same framework on all 18,243 validation images.
2. Use the full validation AP/AR and recall-by-visibility results to decide
   whether to scale YOLO11s training to the full 67,686-image training split
   before reproducing heavier MMDetection/detrex baselines.

## 2026-10-11 — Deformable R-CNN and DETR Baseline Feasibility

Audited the ForestPersons paper for the published detector baselines requested
by Davide and prepared lightweight adapters for future MMDetection/detrex
integration. No new dataset images were downloaded, no full training was
started, no existing YOLO11s or DINOv3 checkpoints were modified, and the
official test split was not evaluated.

Verified paper details:

- Deformable R-CNN:
  - Described as deformable Faster R-CNN with a ResNet-50-based backbone.
  - Implemented with MMDetection.
  - Training hyperparameters: SGD, learning rate 2e-2, batch size 16, weight
    decay 1e-4, 12 epochs.
  - Published ForestPersons RGB benchmark:
    - Validation: AP 65.0, AP50 94.7, AP75 78.5, AR 70.0.
    - Test: AP 66.3, AP50 93.4, AP75 77.5, AR 71.3.

- DETR-family:
  - DETR row:
    - Original DETR-style detector.
    - Implemented with MMDetection.
    - Training hyperparameters: AdamW, learning rate 1e-4, batch size 16,
      weight decay 1e-4, 150 epochs.
    - Published ForestPersons RGB benchmark:
      - Validation: AP 55.3, AP50 93.0, AP75 59.9, AR 68.0.
      - Test: AP 53.9, AP50 88.7, AP75 59.4, AR 67.9.
  - DINO row:
    - DETR-family DINO detector implemented with detrex.
    - This is not the same as our frozen DINOv3 ViT-S/16 feature extractor.
    - Training hyperparameters: AdamW, learning rate 1e-4, batch size 16,
      weight decay 1e-4, 12 epochs.
    - Published ForestPersons RGB benchmark:
      - Validation: AP 59.9, AP50 91.7, AP75 69.1, AR 70.1.
      - Test: AP 65.3, AP50 94.0, AP75 76.2, AR 77.7.

Checkpoint availability:

- No local ForestPersons-trained Deformable R-CNN, DETR, or detrex-DINO
  checkpoints were found.
- No public ForestPersons-trained checkpoints were verified during this pass.
- Any run with public COCO-pretrained weights must be labeled as generic
  pretrained inference, not as published ForestPersons baseline reproduction.

Local environment findings:

- `.venv-yolo` currently has Torch/Torchvision and pycocotools.
- `.venv-dinov3` has Torch/Torchvision, transformers, huggingface_hub, and
  pycocotools.
- Neither environment currently has MMDetection, MMCV, MMEngine, Detectron2,
  detrex, or RF-DETR-style packages.
- No DETR, Deformable R-CNN, or Faster R-CNN weights were found in local
  Hugging Face or Torch caches.

Apple Silicon feasibility:

- Deformable R-CNN is not a good candidate for faithful local MPS training or
  inference because MMDetection DCN/deformable convolution depends on compiled
  custom ops that are CUDA-oriented and fragile on macOS/MPS.
- Plain DETR is more likely to run locally for inference than Deformable R-CNN,
  but faithful ForestPersons training is still unrealistic on an M4 MacBook Pro
  with 16 GB unified memory. The paper trained DETR models on NVIDIA A100 and
  A6000 GPUs.
- detrex-DINO is heavier and should be treated as a CUDA-baseline task rather
  than a local Mac task.

Adapters created:

- `scripts/export_forestpersons_coco_subset.py`
  - Exports a manifest subset as one-class COCO annotations.
  - Maps all standard ForestPersons visibility/pose categories to one `person`
    class.
  - Excludes unknown/no-visibility annotations by default to match the current
    evaluation policy.
  - `--include-unknown-visibility` can be used later if raw annotation coverage
    is needed.
- `scripts/evaluate_external_coco_results.py`
  - Evaluates external COCO-format prediction JSON from MMDetection, detrex,
    Detectron2, or similar frameworks.
  - Reuses the verified COCOeval/local AP-AR path and custom visibility-aware
    metrics.

Adapter smoke tests:

- Exported the selected 600-image validation subset:
  - Output:
    `outputs/baseline_feasibility/forestpersons_val600_oneclass_coco.json`
  - Images: 600.
  - Evaluated annotations: 749.
  - Skipped unknown/no-visibility annotations: 1.
- Evaluated existing YOLO11s COCO-format predictions through the external
  prediction adapter:
  - Output:
    `outputs/baseline_feasibility/external_coco_eval_smoke_yolo11s/summary.json`
  - AP/AP50/AP75/AR and custom metrics matched the verified framework.

Report:

- `outputs/baseline_feasibility/README.md`

Automated tests:

- Command:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src $LOGXY_ARTIFACT_ROOT/.venv-yolo/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
- Result: 16 passed.

Recommended next action:

1. Use a CUDA-backed environment for the published Deformable R-CNN and
   DETR-family baselines.
2. First run generic COCO-pretrained smoke inference on 10-30 validation images
   with MMDetection DETR R50 and, if DCN ops build cleanly, MMDetection
   Deformable Faster R-CNN.
3. Export predictions as COCO result JSON and evaluate them with
   `scripts/evaluate_external_coco_results.py`.
4. Only after the framework smoke tests pass, train on the existing 5,000-image
   subset. Do not claim paper reproduction until ForestPersons-trained
   configurations and weights match the paper.

## 2026-10-11 — Simple DINOv3 Linear Patch Decoder

Implemented and evaluated a genuinely simple DINOv3 detection head for Phase 3
of Davide's specification. This experiment is separate from the existing FCOS
prototype, which was preserved and not retrained or modified.

Architecture:

- Backbone: frozen `facebook/dinov3-vits16-pretrain-lvd1689m`.
- Input: existing cached DINOv3 ViT-S/16 patch features, short-side 672.
- Head: one shared `nn.Linear(384, 5)` applied independently to each patch.
- Outputs per patch:
  - 1 objectness logit.
  - 4 box parameters: center offset x/y plus log width/log height.
- Trainable parameters: 1,925.
- GT assignment: one center patch per ground-truth person, using the existing
  center-patch dense target builder.
- Losses:
  - Focal objectness loss.
  - Smooth L1 box loss on positive center patches only.
- Inference:
  - Existing `decode_predictions` path.
  - Confidence filtering.
  - NMS IoU 0.50.
  - Separate `scale_x` and `scale_y` conversion back to original image
    coordinates.

Difference from FCOS:

- Linear patch head:
  - Independent per-patch prediction.
  - No convolutional context.
  - No multi-positive assignment.
  - No l/t/r/b distance regression.
  - No centerness branch.
  - 1,925 trainable parameters.
- Existing FCOS head:
  - Uses convolutional neighboring-patch context.
  - Uses multi-positive patch assignment inside/near each GT box.
  - Predicts box distances plus centerness.
  - Has substantially more trainable parameters and stronger localization
    capacity.

Files changed:

- `src/forestpersons/dinov3_detector.py`
  - Added `DINOv3LinearPatchHead`.
- `scripts/train_dinov3_detector_head.py`
  - Added `--head linear`.
  - Added per-epoch `latest.pt` and `train_history.json` checkpoint saving.
- `scripts/evaluate_dinov3_detector.py`
  - Added linear-head loading support.
- `scripts/evaluate_forestpersons_framework.py`
  - Added linear-head loading support.
- `tests/test_dinov3_linear_head.py`
  - Added focused tests for output shape, parameter count, dense target scaling,
    decode coordinate conversion, and low-confidence filtering.

Training:

- Train subset: existing 5,000 ForestPersons training images.
- Validation subset: existing 600 ForestPersons validation images.
- Feature cache reused:
  - `outputs/dinov3_detector/features/train_5000_seed20261012_short672`
  - `outputs/dinov3_detector/features/val_600_short672`
- Epochs: 20.
- Learning rate: 0.0005.
- Weight decay: 0.0001.
- Box loss weight: 5.0.
- Seed: 20261013.
- Device: CPU.
- Training time: 1,205 seconds, about 20.1 minutes.
- Positive cells per epoch: 6,429.
- Assignment collisions: 2.

Note:

- An earlier 20-epoch run was interrupted after epoch 17 because the original
  trainer only saved at the end. The trainer was then fixed to checkpoint after
  each epoch, and the completed rerun below is the reported experiment.

Artifacts:

- Checkpoint:
  `outputs/dinov3_detector/head_linear_patch_train5000_seed20261013_rerun/dinov3_head.pt`
- Latest per-epoch checkpoint:
  `outputs/dinov3_detector/head_linear_patch_train5000_seed20261013_rerun/latest.pt`
- Training history:
  `outputs/dinov3_detector/head_linear_patch_train5000_seed20261013_rerun/train_history.json`
- Experiment README:
  `outputs/dinov3_detector/head_linear_patch_train5000_seed20261013_rerun/README.md`
- Evaluation summary:
  `outputs/evaluation_framework/val600_dinov3_linear_patch5k/summary.json`
- COCO predictions:
  `outputs/evaluation_framework/val600_dinov3_linear_patch5k/coco_results.json`
- Confidence sweep:
  `outputs/evaluation_framework/val600_dinov3_linear_patch5k/confidence_sweep.csv`
- Comparison table:
  `outputs/evaluation_framework/val600_dinov3_linear_patch5k/comparison/comparison.csv`

Validation results on the selected 600-image subset:

| Model | Params | AP | AP50 | AP75 | AR@100 | Conf | Recall@0.50 | Precision | FP/image | R@20 | R@40 | R@70 | R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s fine-tuned 5k | n/a | 0.5541 | 0.8941 | 0.5687 | 0.6339 | 0.05 | 0.9039 | 0.7650 | 0.3467 | 0.7701 | 0.8765 | 0.9741 | 0.9717 |
| DINOv3 FCOS 5k | n/a | 0.3113 | 0.7564 | 0.1738 | 0.4368 | 0.60 | 0.7784 | 0.7127 | 0.3917 | 0.5632 | 0.7235 | 0.8601 | 0.9245 |
| DINOv3 linear patch 5k | 1,925 | 0.0614 | 0.2615 | 0.0050 | 0.2889 | 0.30 | 0.1041 | 0.3939 | 0.2000 | 0.0460 | 0.1294 | 0.0984 | 0.1368 |

Maximum recall over evaluated thresholds:

- DINOv3 linear patch head:
  - Threshold: 0.001.
  - Recall@IoU 0.50: 0.8451.
  - FP/image: 148.53.

Interpretation:

- The simple linear decoder is a useful lower-bound experiment but is not
  competitive.
- It can reach high recall only by accepting an unusable number of false
  positives.
- At practical FP/image budgets, recall collapses, especially at 20%
  visibility.
- The gap to FCOS strongly suggests that neighboring-patch context,
  multi-positive assignment, and centerness/objectness calibration are important
  for ForestPersons.

Automated tests:

- Command:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src $LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
- Result: 20 passed.

Recommended next action:

1. Do not invest further in independent per-patch linear decoding as a detector.
2. For the next DINOv3 phase, try a still-light but slightly more structured
   decoder, such as a 1x1 linear projection plus one depthwise 3x3 context
   layer, while keeping the parameter count small and comparing directly
   against FCOS.
3. If the priority is published baselines, switch back to CUDA-backed
   MMDetection/detrex smoke tests before adding more DINOv3 variants.

## 2026-10-11 — DINOv3 patch-kNN anomaly scoring pilot

Goal:

- Test Davide's patch-kNN idea using frozen DINOv3 ViT-S/16 patch features as an
  anomaly-localization signal.
- Measure whether person-overlapping patches are farther from normal forest
  background patches than non-person patches.
- Keep this separate from bounding-box detection unless a proposal method is
  explicitly defined.

Implementation:

- Added `src/forestpersons/patch_knn.py`.
- Added `scripts/run_dinov3_patch_knn_anomaly.py`.
- Added `tests/test_patch_knn.py`.
- Reused cached DINOv3 features:
  - `outputs/dinov3_detector/features/train_5000_seed20261012_short672`
  - `outputs/dinov3_detector/features/val_600_short672`
- Built a background reference bank from training-image patches that do not
  overlap person bounding boxes.
- Applied a 1-patch safety margin around boxes before selecting background
  patches to reduce person contamination.
- Used normalized patch features and cosine nearest-neighbor distance:
  `score = 1 - max_cosine_similarity(background_bank, patch_feature)`.
- Used CPU-friendly batched matrix multiplication, with no FAISS dependency.

Reference bank:

- Source: existing 5,000-image training subset.
- Sampled training images: 500.
- Bank size: 5,000 background patches.
- Feature dimension: 384.
- Candidate background patches considered: 766,639.
- Safety margin: 1 DINO patch, equal to 16 resized pixels.
- Estimated bank memory: 7.32 MiB as float32.
- Seed: 20261014.

Pilot runtime estimate:

- A 50-image validation pilot completed in 7.98 seconds.
- This indicated the full 600-image validation run would be comfortably below
  the 2-hour limit.

Full selected-val600 results:

- Validation images: 600.
- Validation patches: 1,917,636.
- Person-overlapping patches: 41,639.
- Background patches: 1,875,997.
- Runtime: 26.79 seconds total, 0.045 seconds/image.

| Group | Person patches | Background patches | AUROC | AP |
| --- | ---: | ---: | ---: | ---: |
| Overall | 41,639 | 1,875,997 | 0.8037 | 0.1338 |
| Visibility 20 | 7,357 | 1,875,997 | 0.7770 | 0.0216 |
| Visibility 40 | 9,151 | 1,875,997 | 0.7941 | 0.0339 |
| Visibility 70 | 11,544 | 1,875,997 | 0.8036 | 0.0441 |
| Visibility 100 | 13,587 | 1,875,997 | 0.8248 | 0.0583 |

Interpretation:

- Patch-kNN has real patch-level signal: person-overlapping patches usually
  score more anomalous than background.
- The signal improves with visibility, from AUROC 0.7770 at 20% visibility to
  AUROC 0.8248 at 100% visibility.
- AP is low because positive person patches are sparse and many unusual
  non-person regions also score highly.
- Qualitative heatmaps show that high anomaly scores can correspond to people,
  but also to unusual vegetation, shadows, blur, edges, and bright objects.
- This is an exploratory anomaly cue, not a detector. It should not be compared
  to YOLO11s or FCOS as a bounding-box detector without a defined proposal
  generation step.

Artifacts:

- Experiment README:
  `outputs/dinov3_patch_knn/val600_bank5000_seed20261014/README.md`
- Summary:
  `outputs/dinov3_patch_knn/val600_bank5000_seed20261014/summary.json`
- Per-image metrics:
  `outputs/dinov3_patch_knn/val600_bank5000_seed20261014/image_metrics.csv`
- Reference bank:
  `outputs/dinov3_patch_knn/val600_bank5000_seed20261014/reference_bank.pt`
- Heatmaps:
  `outputs/dinov3_patch_knn/val600_bank5000_seed20261014/heatmaps/`

Automated tests:

- Command:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src $LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
- Result: 25 passed.

Limitations:

- Patch labels are derived from overlap with resized GT boxes; this evaluates
  localization signal but not box detection quality.
- Visibility-specific metrics compare each visibility group's positives against
  the shared background-patch pool, so they should be read as discrimination
  diagnostics rather than independent detection benchmarks.
- Heatmaps are qualitative and not yet stratified into a curated visibility
  gallery.
- The current implementation uses exact batched comparison against a small
  bank. Larger banks may improve coverage but will increase runtime and memory.

Recommended next action:

1. Keep patch-kNN as a diagnostic/anomaly baseline.
2. If Davide wants an anomaly-detector comparison, define a proposal extraction
   method from heatmaps and evaluate those proposals with the existing COCO
   framework.
3. Otherwise, prioritize published detector baselines or full-dataset scaling of
   the strongest supervised models, because patch-kNN alone is not yet a
   person detector.

## 2026-10-11 — CUDA preparation for published Deformable R-CNN and DETR baselines

Goal:

- Prepare reproducible CUDA-side experiments for ForestPersons published
  detection baselines without installing CUDA/MMDetection locally and without
  claiming unrun results.
- Target Deformable Faster R-CNN R50-FPN with deformable convolutions and
  original DETR R50.

Verified context:

- Existing paper/audit findings say Deformable R-CNN is a Deformable Faster
  R-CNN style detector with a ResNet-50 backbone.
- DETR is the original DETR-family detector.
- The paper states most baselines except YOLOv11, DINO, and CZDet used
  MMDetection; paper DINO is detrex DINO, not DINOv3.
- No ForestPersons-trained Deformable R-CNN or DETR checkpoints were verified.
- Therefore, prepared checkpoint sources are COCO-pretrained only and must not
  be described as reproduced ForestPersons baselines.

Official implementation choices:

- Use MMDetection 2.x for both models:
  - `mmdetection==2.28.2`
  - `mmcv-full==1.7.1`
  - `torch==1.13.1`
  - `torchvision==0.14.1`
  - CUDA 11.7
- This version line was selected because it supports the classic MMDetection
  configs and DCN CUDA/MMCV operators. It is not confirmed as the exact paper
  environment.

Official COCO-pretrained sources:

- Deformable Faster R-CNN R50-FPN dconv c3-c5:
  - Config:
    `configs/dcn/faster_rcnn_r50_fpn_dconv_c3-c5_1x_coco.py`
  - Checkpoint:
    `https://download.openmmlab.com/mmdetection/v2.0/dcn/faster_rcnn_r50_fpn_dconv_c3-c5_1x_coco/faster_rcnn_r50_fpn_dconv_c3-c5_1x_coco_20200130-d68aed1e.pth`
- DETR R50:
  - Config:
    `configs/detr/detr_r50_8x2_150e_coco.py`
  - Checkpoint:
    `https://download.openmmlab.com/mmdetection/v2.0/detr/detr_r50_8x2_150e_coco/detr_r50_8x2_150e_coco_20201130_194835-2c4b8974.pth`

Dataset export update:

- Fixed `scripts/export_forestpersons_coco_subset.py` to prefer manifest
  `image_id`/`id` when available.
- Reason: the official train annotation JSON contains duplicate `file_name`
  values for some images, so selecting by filename alone can over-select.
- Regenerated one-class exports:
  - `outputs/baseline_feasibility/forestpersons_train5000_oneclass_coco.json`
    - 5,000 images.
    - 6,415 annotations.
    - Category id 1, `person`.
  - `outputs/baseline_feasibility/forestpersons_val600_oneclass_coco.json`
    - 600 images.
    - 749 evaluated annotations.
    - Category id 1, `person`.
    - 1 unknown-visibility annotation skipped.
- Export checks:
  - Unique image ids within train5000: 5,000/5,000.
  - Unique image ids within val600: 600/600.
  - Train/val filename overlap: 0.
  - Train/val numeric image id overlap: 45. This appears to be split-local id
    reuse across official JSON files, not image leakage, because filenames do
    not overlap.
  - All annotation image ids are present in their exported split.
  - All exported annotation category ids are 1.
  - No non-positive exported boxes found.

Files created:

- `experiments/published_baselines_cuda/README.md`
- `experiments/published_baselines_cuda/environment_cuda_mmdet2.yml`
- `experiments/published_baselines_cuda/configs/forestpersons_deformable_faster_rcnn_r50_fpn_dconv_c3-c5_1x_train5000.py`
- `experiments/published_baselines_cuda/configs/forestpersons_detr_r50_8x2_150e_train5000.py`
- `scripts/verify_mmdet_cuda_env.py`
- `scripts/mmdet_infer_forestpersons.py`
- `tests/test_coco_subset_export.py`
- `tests/test_published_baseline_cuda_prep.py`

Prepared commands:

- CUDA environment verification:
  `python scripts/verify_mmdet_cuda_env.py`
- Generic COCO-pretrained smoke inference for 10-30 validation images using
  official MMDetection configs and checkpoint paths.
- External evaluation via:
  `scripts/evaluate_external_coco_results.py`
- Fine-tuning commands for train5000 were documented but not executed.

Estimated requirements:

- Deformable Faster R-CNN smoke inference:
  - Approximately 6-10 GB VRAM for batch 1.
  - Requires MMCV DCN CUDA ops.
- Deformable Faster R-CNN train5000 fine-tuning:
  - Approximately 12-16 GB VRAM for small batch; 24 GB preferred.
  - Estimated 1-4 hours on a single RTX 3090/A5000-class GPU.
- DETR R50 smoke inference:
  - Approximately 8-12 GB VRAM for batch 1.
- DETR R50 train5000 fine-tuning:
  - Approximately 16-24 GB VRAM minimum for small batch; 24-48 GB preferred.
  - 150 epochs likely requires many hours to more than a day on a single GPU.

Automated tests:

- Command:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src:$LOGXY_ARTIFACT_ROOT $LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
- Result: 31 passed.

Remaining blockers:

- No CUDA machine has been used yet for these baselines.
- No checkpoints were downloaded in this step.
- MMDetection/MMCV custom ops were not installed or validated locally.
- Exact ForestPersons paper configs and trained checkpoints remain unavailable
  in the verified materials.
- Generic COCO-pretrained inference will be a smoke test only, not a published
  ForestPersons baseline reproduction.

Recommended next action:

1. Move or sync the project to a CUDA Linux machine.
2. Create the documented `logxy-mmdet2` environment and run
   `scripts/verify_mmdet_cuda_env.py`.
3. After approval to download the two COCO checkpoints, run 30-image smoke
   inference for DETR first, then Deformable Faster R-CNN.
4. Evaluate the smoke predictions with `scripts/evaluate_external_coco_results.py`.
5. Only after both smoke tests pass, consider train5000 fine-tuning.

## 2026-10-11 — RX and EfficientAD anomaly-baseline pass

Goal:

- Address Davide's Phase 2 anomaly-baseline requirement after the DINOv3
  patch-kNN experiment.
- Implement a simple classical RX anomaly baseline locally.
- Assess EfficientAD feasibility without downloading new data, installing CUDA,
  or claiming unrun results.

Method review:

- RX / Reed-Xiaoli detector:
  - Classical anomaly detector originally developed for multi-band optical /
    hyperspectral data.
  - Uses a background mean and covariance, then scores each observation with
    squared Mahalanobis distance:
    `(x - mu)^T Sigma^-1 (x - mu)`.
  - Adapted here to RGB UAV imagery by treating local RGB patch statistics as
    the feature vector.
- EfficientAD:
  - WACV 2024 method for visual anomaly detection.
  - Uses a lightweight feature extractor, student-teacher discrepancy for local
    anomalies, and an autoencoder branch for global/logical anomalies.
  - Common public path is an Anomalib implementation based on community
    EfficientAD reproductions.
  - No verified ForestPersons-trained EfficientAD weights are available.

RX implementation:

- Added `src/forestpersons/rx_anomaly.py`.
- Added `scripts/run_rx_anomaly_baseline.py`.
- Added `tests/test_rx_anomaly.py`.
- Feature representation:
  - Per 16 x 16 resized patch.
  - `[mean_r, mean_g, mean_b, std_r, std_g, std_b]` in RGB `[0, 1]`.
- Patch grid:
  - Short side 672.
  - Patch size 16.
  - Same patch-label definition as DINOv3 patch-kNN.
- Background fitting:
  - Train data only: existing train5000 subset.
  - Sampled training images: 500.
  - Background patches: 50,000.
  - Person regions excluded with a 1-patch safety margin.
  - Covariance regularization:
    `cov + I * 0.001 * mean(diag(cov))`.
- Validation:
  - Existing selected val600 subset.
  - Patch-level AUROC/AP.
  - Visibility-specific positive patches compared against the shared background
    patch pool, matching the patch-kNN diagnostic protocol.

Runtime estimate and execution:

- 50-image pilot completed in 25.26 seconds including background fitting.
- Full val600 run was therefore below the 2-hour threshold and was executed.
- Full runtime: 55.25 seconds including background fitting.

RX selected-val600 results:

| Group | Person patches | Background patches | AUROC | AP |
| --- | ---: | ---: | ---: | ---: |
| Overall | 41,639 | 1,875,997 | 0.5787 | 0.0314 |
| Visibility 20 | 7,357 | 1,875,997 | 0.5499 | 0.0047 |
| Visibility 40 | 9,151 | 1,875,997 | 0.5871 | 0.0073 |
| Visibility 70 | 11,544 | 1,875,997 | 0.5723 | 0.0089 |
| Visibility 100 | 13,587 | 1,875,997 | 0.5942 | 0.0118 |

Comparison with DINOv3 patch-kNN:

| Method | Feature dim | Background/reference patches | Overall AUROC | Overall AP |
| --- | ---: | ---: | ---: | ---: |
| RX RGB mean/std | 6 | 50,000 | 0.5787 | 0.0314 |
| DINOv3 patch-kNN | 384 | 5,000 | 0.8037 | 0.1338 |

Interpretation:

- RX is feasible and very lightweight on Apple Silicon CPU.
- RX is much weaker than DINOv3 patch-kNN because raw RGB patch statistics
  mostly measure color/illumination rarity rather than semantic person cues.
- High RX scores often correspond to shadows, roads, bright vegetation, seasonal
  color, or other low-level visual outliers.
- RX should be reported as a classical anomaly baseline, not a detector.

EfficientAD feasibility:

- Feasible in principle on Apple Silicon for small pilots, but not implemented
  in this step.
- Reasons:
  - EfficientAD requires training a student and autoencoder on normal data; it
    is not a zero-training detector like RX.
  - ForestPersons does not provide a clean normal-only forest training split, so
    we would need a carefully constructed background/normal protocol or masked
    training strategy.
  - Public implementations would introduce a larger dependency stack, likely
    Anomalib/PyTorch Lightning, and may assume industrial anomaly datasets.
  - No verified ForestPersons EfficientAD checkpoint exists.
  - Runtime/memory on M4 16 GB is uncertain until a dedicated small pilot is
    scoped.
- No EfficientAD metrics were produced, and no EfficientAD result is claimed.

Artifacts:

- RX summary:
  `outputs/rx_anomaly/val600_rgb6_bg50000_seed20261015/summary.json`
- RX per-image metrics:
  `outputs/rx_anomaly/val600_rgb6_bg50000_seed20261015/image_metrics.csv`
- RX model:
  `outputs/rx_anomaly/val600_rgb6_bg50000_seed20261015/rx_model.json`
- RX background features:
  `outputs/rx_anomaly/val600_rgb6_bg50000_seed20261015/background_features.npy`
- RX heatmaps:
  `outputs/rx_anomaly/val600_rgb6_bg50000_seed20261015/heatmaps/`
- RX experiment README:
  `outputs/rx_anomaly/val600_rgb6_bg50000_seed20261015/README.md`

Automated tests:

- Command:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src:$LOGXY_ARTIFACT_ROOT $LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
- Result: 34 passed.

Recommended next action:

1. Keep RX as the classical anomaly baseline.
2. Do not compare RX directly to YOLO/FCOS as a detector unless we define a
   heatmap-to-proposal method.
3. If EfficientAD is still required, prepare a small explicit pilot:
   200-500 normal/background-oriented train images, masked person regions,
   Anomalib EfficientAD in a separate environment, and evaluation with the same
   patch-level protocol before considering full train5000.

## 2026-10-11 — Google Colab workflow prepared for MMDetection baselines

Goal:

- Prepare a reliable Google Colab Free/T4 execution workflow for published
  baseline smoke tests:
  - DETR R50.
  - Deformable Faster R-CNN R50-FPN with DCN.
- Do not run GPU inference locally and do not start fine-tuning.

Compatibility decision:

- Kept the MMDetection 2.x architecture path because it directly supports the
  official model-zoo configs selected for the paper-style baselines:
  - `configs/detr/detr_r50_8x2_150e_coco.py`
  - `configs/dcn/faster_rcnn_r50_fpn_dconv_c3-c5_1x_coco.py`
- Avoided modifying Colab's default Python/PyTorch runtime in-place.
- Added an isolated micromamba workflow using:
  - Python 3.10.
  - PyTorch 1.13.1.
  - Torchvision 0.14.1.
  - CUDA runtime 11.7.
  - MMCV-full 1.7.1.
  - MMDetection v2.28.2.
- This is designed to be more robust against current Colab Python version
  changes than attempting to install old MMDetection 2.x directly into the base
  notebook environment.

Files created:

- `experiments/published_baselines_cuda/colab/LogXY_ForestPersons_MMdetection_Smoke.ipynb`
- `experiments/published_baselines_cuda/colab/setup_mmdet2_colab.sh`
- `experiments/published_baselines_cuda/colab/download_checkpoints_colab.sh`
- `experiments/published_baselines_cuda/colab/run_smoke30_colab.sh`

Files modified:

- `experiments/published_baselines_cuda/README.md`
  - Added Colab-specific setup/run/upload instructions and architecture support
    notes.
- `scripts/mmdet_infer_forestpersons.py`
  - Kept MMDetection 2.x as the target.
  - Added defensive support for MMDetection 3-style `DetDataSample`
    predictions to make accidental version mismatches easier to diagnose.
- `tests/test_published_baseline_cuda_prep.py`
  - Added coverage for the MMDetection 3-style prediction shape adapter.

Colab workflow summary:

1. Mount Google Drive.
2. Use `/content/drive/MyDrive/LogXY` as persistent project root.
3. Verify GPU with `nvidia-smi`.
4. Run `setup_mmdet2_colab.sh` to create the isolated `logxy-mmdet2`
   micromamba environment and clone MMDetection v2.28.2.
5. Run `scripts/verify_mmdet_cuda_env.py` inside that environment.
6. Download COCO-pretrained DETR and DCN Faster R-CNN checkpoints into Drive.
7. Run `run_smoke30_colab.sh` to produce COCO-format prediction JSON for the
   first 30 val600 images and evaluate with our existing external-results
   adapter.

Architecture support status:

- DETR R50:
  - Supported through official MMDetection 2.x DETR R50 COCO config/checkpoint.
  - Smoke test remains COCO-pretrained inference, not ForestPersons training.
- Deformable Faster R-CNN R50-FPN/DCN:
  - Supported through official MMDetection 2.x DCN Faster R-CNN config/checkpoint.
  - DCN is preserved; no plain Faster R-CNN substitution was made.
  - Requires `mmcv-full` CUDA ops to install/load successfully on Colab.

Not executed:

- No Colab runtime was started from this machine.
- No checkpoint was downloaded locally.
- No GPU inference, evaluation, or training was run for DETR/DCN.

Automated tests:

- Command:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src:$LOGXY_ARTIFACT_ROOT $LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
- Result: 35 passed.

Remaining blockers:

- Need to run the notebook on Colab Free/T4.
- Need live confirmation that `mmcv-full==1.7.1` installs successfully in the
  isolated Colab environment.
- Google Drive must contain the LogXY project, required val600 images, COCO
  export, scripts, and source package.

Recommended next action:

1. Upload/sync the full `LogXY` project folder to Google Drive at
   `/content/drive/MyDrive/LogXY`.
2. Open the prepared Colab notebook and run cells through environment
   verification.
3. If verification passes, download checkpoints and execute the 30-image smoke
   test.

## 2026-10-11 — Colab smoke-test handoff bundle prepared

Goal:

- Prepare the existing Colab workflow for the first real Google Colab Free/T4
  smoke test.
- Avoid uploading unnecessary local artifacts such as virtual environments,
  cached DINOv3 features, old outputs, or the full ForestPersons dataset.

Fixes and validation:

- Created a dedicated smoke manifest:
  `outputs/baseline_feasibility/forestpersons_val600_smoke30_manifest.json`.
- Verified all first 30 images referenced by
  `forestpersons_val600_oneclass_coco.json` exist locally.
- Updated `run_smoke30_colab.sh` so smoke evaluation uses the same 30-image
  manifest as smoke inference, instead of evaluating 30-image predictions
  against all 600 validation images.
- Updated the Colab notebook path-check cell to verify:
  - `forestpersons_val600_oneclass_coco.json`
  - `forestpersons_val600_smoke30_manifest.json`
  - `data/annotations/val.json`
  - required scripts/source files
  - the first 30 image files
- Added explicit `$HOME/.local/bin` PATH handling for micromamba across Colab
  scripts and notebook verification.
- Added `scripts/prepare_colab_smoke_bundle.py`.

Prepared upload artifacts:

- Folder:
  `outputs/colab_upload/LogXY`
  - Size: 37 MB.
  - Files: 56.
  - JPEGs: 30.
- Zip:
  `outputs/colab_upload/LogXY_colab_smoke30.zip`
  - Size: about 12 MB.

The upload bundle is intended to become:

- Google Drive folder: `/content/drive/MyDrive/LogXY`

It contains only the files needed for the 30-image smoke test:

- required source package files under `src/forestpersons/`
- required scripts
- Colab notebook and shell scripts
- val annotation JSON
- val600 COCO export
- smoke30 manifest
- first 30 ForestPersons validation images

Not executed:

- No Colab GPU inference.
- No checkpoint download.
- No fine-tuning.
- No completed detector/anomaly outputs were modified.

Automated tests:

- Command:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src:$LOGXY_ARTIFACT_ROOT $LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
- Result: 36 passed.

Next manual step:

- Upload/extract the prepared bundle to Google Drive, open the notebook, run
  through the `nvidia-smi` GPU verification cell, and report that output before
  running the environment installation.

## 2026-10-12 — Fixed Colab micromamba strict-Bash setup failure

Context:

- Google Drive mount succeeded in Colab.
- The 30 smoke-test images were verified.
- Colab allocated an NVIDIA Tesla T4 with about 15 GB VRAM.
- The MMDetection setup cell failed before environment installation completed:
  `setup_mmdet2_colab.sh: line 112: MAMBA_ROOT_PREFIX: unbound variable`.

Fix:

- Updated `experiments/published_baselines_cuda/colab/setup_mmdet2_colab.sh`.
- Explicitly exports:
  - `MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${HOME}/micromamba}"`
  - `MAMBA_NO_BANNER=1`
- Added a `find_micromamba` helper so reruns can find micromamba after a
  partial install in:
  - `$PATH`
  - `$HOME/.local/bin/micromamba`
  - `$HOME/bin/micromamba`
  - `/usr/local/bin/micromamba`
- Uses the resolved micromamba binary for all setup commands.
- Prints the micromamba path and root prefix for debugging.
- Leaves the MMDetection 2.x dependency choices unchanged:
  - Python 3.10
  - PyTorch 1.13.1
  - Torchvision 0.14.1
  - CUDA runtime 11.7
  - MMCV-full 1.7.1
  - MMDetection v2.28.2

Related updates:

- Updated `run_smoke30_colab.sh` to export the same `MAMBA_ROOT_PREFIX`.
- Updated the notebook verification cell to export `MAMBA_ROOT_PREFIX` before
  calling `micromamba run`.
- Regenerated the minimal Drive upload bundle:
  - Folder: `outputs/colab_upload/LogXY`
  - Zip: `outputs/colab_upload/LogXY_colab_smoke30.zip`

Validation:

- Shell syntax checks:
  - `bash -n experiments/published_baselines_cuda/colab/download_checkpoints_colab.sh`
  - `bash -n experiments/published_baselines_cuda/colab/run_smoke30_colab.sh`
  - `bash -n experiments/published_baselines_cuda/colab/setup_mmdet2_colab.sh`
  - Result: passed.
- Notebook JSON validation:
  - Result: passed.
- Targeted CUDA-prep tests:
  - `tests/test_published_baseline_cuda_prep.py`
  - Result: 6 passed.
- Full local test suite:
  - Command:
    `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src:$LOGXY_ARTIFACT_ROOT $LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python -m pytest $LOGXY_ARTIFACT_ROOT/tests -q`
  - Result: 36 passed.

Next manual step:

- Sync the corrected `setup_mmdet2_colab.sh` and notebook to Google Drive, then
  rerun only the MMDetection setup cell.

## 2026-10-12 — Repository audit and experiment registry added

Context:

- The project had grown from Phase 1 ForestPersons preparation into multiple
  pilot experiments: YOLO11, DINOv3 detector heads, DINOv3 patch-kNN, RX anomaly
  scoring, and CUDA/Colab preparation for DETR and Deformable Faster R-CNN.
- The user requested a cleanup-oriented audit before starting new experiments.

Completed:

- Added a read-only repository audit:
  - `docs/audit/repository_audit_2026-10-12.md`
- Added an experiment registry:
  - `docs/experiment_registry/README.md`
  - `docs/experiment_registry/experiments.csv`
- Updated `README.md` and `AGENTS.md` so future sessions start from the audit
  and registry instead of treating Phase 1 as the only active project state.

Important preservation note:

- No datasets, checkpoints, cached DINOv3 features, metrics, experiment outputs,
  or scripts were moved, renamed, deleted, downloaded, trained, or evaluated in
  this cleanup step.

Current organization status:

- Dataset preparation: completed for annotation validation, train5000, and
  val600 pilot subsets.
- YOLO11 baselines: completed for pretrained and train5000 fine-tuned pilot
  evaluations.
- DINOv3 experiments: completed for FCOS prototypes, linear patch head, and
  patch-kNN anomaly scoring on pilot subsets.
- RX anomaly baseline: completed on val600 patch-level protocol.
- DETR and Deformable Faster R-CNN: CUDA/Colab workflows prepared, but no
  verified GPU inference or training result yet.
- EfficientAD: feasibility only.
- Fusion, LoRA, full-dataset training, and edge deployment: not started.

Recommended next cleanup step:

- Add lightweight README files to high-risk folders such as `data/`, `outputs/`,
  `outputs/dinov3_detector/`, `outputs/colab_upload/`, and `scripts/` before
  moving any artifacts.

## 2026-10-12 — DINOv3 LoRA + FCOS infrastructure implemented

Context:

- The project resumed Davide's Phase 3 ForestPersons DINOv3 work after
  repository cleanup.
- Objective: prepare a controlled comparison between the existing frozen DINOv3
  + FCOS-style detection head and a LoRA-adapted DINOv3 backbone using the same
  FCOS head.
- This step implemented and validated infrastructure only. It did not start the
  train400/train500 pilot or full train5000 training.

Implemented:

- Added custom LoRA utilities:
  - `src/forestpersons/dinov3_lora.py`
- Added online image-based LoRA + FCOS training/smoke script:
  - `scripts/train_dinov3_lora_fcos.py`
- Extended the verified evaluation framework with a `dinov3_lora` detector mode:
  - `scripts/evaluate_forestpersons_framework.py`
- Added focused tests:
  - `tests/test_dinov3_lora.py`
- Updated the experiment registry to record this as infrastructure/smoke work,
  not a scientific pilot result.

Verified DINOv3 attention module names:

- Actual model class:
  `transformers.models.dinov3_vit.modeling_dinov3_vit.DINOv3ViTModel`
- Linear attention projections appear under:
  - `model.layer.N.attention.k_proj`
  - `model.layer.N.attention.v_proj`
  - `model.layer.N.attention.q_proj`
  - `model.layer.N.attention.o_proj`
- Initial LoRA targets:
  - `attention.q_proj`
  - `attention.v_proj`
- Applied targets: q/v projections in all 12 transformer layers, 24 LoRA-wrapped
  Linear modules total.

Parameter status:

- Original DINOv3 backbone parameters remain frozen.
- Trainable LoRA parameters: 73,728.
- Trainable FCOS head parameters: 524,646.
- Total trainable parameters for LoRA + FCOS: 598,374.
- Total parameters in loaded backbone + head: 22,194,918.

Smoke validation:

- Command: 10 training images, 1 pass, batch size 1, gradient accumulation 2,
  MPS device, short side 672.
- Output directory:
  `outputs/dinov3_lora/smoke10_infrastructure_seed20261012/`
- Result:
  - Images: 10.
  - Optimizer steps: 5.
  - Loss: 1.36844.
  - Classification loss: 0.02038.
  - Box loss: 0.32496.
  - Centerness loss: 0.69814.
  - Positive cells: 64.
  - LoRA gradients: 48 tensors with gradients, all nonzero.
  - FCOS head gradients: 18 tensors with gradients, all nonzero.
  - Runtime for the 10-image pass: 18.44 seconds.
  - MPS current allocated memory after epoch: about 104 MB.
  - MPS driver allocated memory: about 11.29 GB.
- Saved smoke checkpoint:
  `outputs/dinov3_lora/smoke10_infrastructure_seed20261012/dinov3_lora_fcos.pt`

Evaluation-framework compatibility smoke:

- Ran `dinov3_lora` evaluation mode on 2 validation images using the smoke
  checkpoint.
- Output directory:
  `outputs/dinov3_lora/smoke10_infrastructure_seed20261012/eval_val2_framework_smoke/`
- Result: completed and wrote `summary.json`, `coco_results.json`, and
  `confidence_sweep.csv`.
- The metrics are not meaningful because the checkpoint is only a 10-image
  infrastructure smoke checkpoint.

Tests:

- New LoRA-focused tests:
  - `tests/test_dinov3_lora.py`
  - Result before full suite: 7 passed.

Limitations:

- This is not a trained LoRA detector and should not be compared with YOLO11s or
  frozen-DINOv3 FCOS metrics.
- Existing frozen feature caches cannot be reused for LoRA optimization because
  LoRA changes the backbone outputs.
- Current LoRA path uses online image forwarding and is therefore much slower
  than cached-head-only training/evaluation.
- Full pilot training still needs an approved train400/train500 run.

## 2026-10-12 — ForestPersons Phase 1-2 consolidation report

Context:

- The project deadline is Friday, October 16, 2026.
- The current scope is ForestPersons only.
- Published detector baselines should be used as literature references rather
  than retrained this week.
- DINOv3 + LoRA infrastructure exists, but no real LoRA pilot training was
  started in this task.

Completed:

- Created:
  `docs/reports/forestpersons_phase1_phase2_2026-10-12.md`
- Consolidated ForestPersons dataset evidence:
  - Official train/val/test split sizes.
  - Category mapping from pose/visibility classes to one `person` class.
  - train5000 and val600 subset distributions.
  - Visibility-level annotation counts.
  - train/validation leakage check from existing YOLO conversion summary.
  - Evaluation protocol and limitations.
- Verified published ForestPersons benchmark values from the paper's Table 3 for:
  - YOLOv11.
  - DETR.
  - Deformable R-CNN.
  - Faster R-CNN.
  - DINO object detector, explicitly not DINOv3.
- Consolidated existing local pilot results for:
  - Fine-tuned YOLO11s on train5000/val600.
  - Frozen DINOv3 + FCOS.
  - Frozen DINOv3 + linear patch head.
  - DINOv3 patch-kNN anomaly scoring.
  - RX Mahalanobis anomaly scoring.
- Marked EfficientAD as not executed.

No training, Colab setup, dataset download, model download, or repository
reorganization was performed.

Status:

- Phase 1 can reasonably be considered complete for the ForestPersons-only pilot
  scope.
- Phase 2 can reasonably be considered complete for the ForestPersons-only
  scope, with published baselines documented as literature references and our
  own YOLO11s pilot retained for internal comparison.

Next approved research task:

- Run the first real ForestPersons DINOv3 LoRA + FCOS pilot training experiment.

## 2026-10-12 — First real DINOv3 LoRA + FCOS train400 pilot

Context:

- Phase 3 ForestPersons DINOv3 work began after Phase 1-2 consolidation.
- Goal: run a controlled LoRA pilot without starting full train5000 training.
- Existing datasets, frozen-feature caches, frozen DINOv3 checkpoints, YOLO
  checkpoints, and previous evaluation outputs were preserved.

Training configuration:

- Script: `scripts/train_dinov3_lora_fcos.py`.
- Train subset:
  `outputs/subsets/forestpersons_train_400_seed20261011_manifest_proposal.json`.
- Evaluation subset:
  `outputs/subsets/forestpersons_val_600_seed20261010_manifest.json`.
- Output directory:
  `outputs/dinov3_lora/train400_seed20261012_r4_qv_fcosinit_e2/`.
- Device: MPS.
- Epochs: 2.
- Batch size: 1.
- Gradient accumulation: 4.
- Seed: 20261012.
- LoRA targets:
  - `attention.q_proj`
  - `attention.v_proj`
  - all 12 DINOv3 transformer layers.
- LoRA rank: 4.
- LoRA alpha: 16.
- LoRA dropout: 0.05.
- Original DINOv3 backbone weights frozen.
- Trainable parameters:
  - LoRA: 73,728.
  - FCOS head: 524,646.
  - Total trainable: 598,374.

Head initialization:

- The FCOS head was explicitly initialized from the existing frozen-DINOv3 FCOS
  train5000 checkpoint:
  `outputs/dinov3_detector/head_v3_fcos_train5000_seed20261012/dinov3_head.pt`.
- The checkpoint loaded successfully with `head: fcos`.
- This pilot is therefore not a from-scratch head comparison. It tests whether a
  small LoRA adaptation can improve the already trained FCOS head.

Training results:

| Epoch | Images | Optimizer steps | Loss | Classification | Box | Centerness | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 400 | 100 | 0.63269 | 0.000738 | 0.018690 | 0.594573 | 456.19 |
| 2 | 400 | 200 | 0.61959 | 0.000679 | 0.013699 | 0.591510 | 476.46 |

Gradient status:

- Epoch 1:
  - LoRA tensors with nonzero gradients: 48/48.
  - FCOS head tensors with nonzero gradients: 18/18.
- Epoch 2:
  - LoRA tensors with nonzero gradients: 48/48.
  - FCOS head tensors with nonzero gradients: 18/18.

Runtime and memory:

- Total training runtime: 932.83 seconds, about 15.55 minutes.
- Peak observed MPS driver allocation from epoch summaries:
  11,297,947,648 bytes, about 10.52 GiB.
- No memory failure or MPS warning was reported.

Evaluation:

- Script: `scripts/evaluate_forestpersons_framework.py`.
- Detector mode: `dinov3_lora`.
- Output directory:
  `outputs/dinov3_lora/train400_seed20261012_r4_qv_fcosinit_e2/eval_val600/`.
- Evaluation uses online DINOv3 + LoRA feature extraction, not cached frozen
  features.
- End-to-end validation runtime:
  - 263.38 seconds for 600 images.
  - 0.43896 seconds/image.
  - 2.28 images/second.

Val600 COCO metrics:

| Model | AP | AP50 | AP75 | AR@100 |
| --- | ---: | ---: | ---: | ---: |
| Frozen DINOv3 + FCOS train5000 | 0.3113 | 0.7564 | 0.1738 | 0.4368 |
| DINOv3 LoRA + FCOS train400 e2 | 0.3334 | 0.7893 | 0.2211 | 0.4622 |

Val600 matched-FP/custom metrics:

| Model | Conf | Recall | Precision | FP/image | R@20 | R@40 | R@70 | R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen DINOv3 + FCOS train5000 | 0.60 | 0.7784 | 0.7127 | 0.3917 | 0.5632 | 0.7235 | 0.8601 | 0.9245 |
| DINOv3 LoRA + FCOS train400 e2 | 0.60 | 0.8011 | 0.7643 | 0.3083 | 0.5747 | 0.7706 | 0.8860 | 0.9340 |

Interpretation:

- The pilot is stable and produced a measurable improvement over the frozen
  DINOv3 + FCOS train5000 baseline on the selected val600 subset.
- The comparison is not a matched training comparison:
  - LoRA used only train400 for 2 epochs.
  - The FCOS head was initialized from the stronger frozen-DINOv3 train5000
    checkpoint.
  - The frozen baseline uses cached frozen DINOv3 features and a head trained on
    train5000 for 20 epochs.
- The result is still useful: small attention adaptation appears to improve the
  already trained FCOS head without exploding false positives.

Feasibility:

- M4/MPS full train5000 LoRA training is feasible in memory, but likely slow.
- Based on train400 runtime, one train5000 epoch would be roughly 95-100 minutes
  at similar throughput; multi-epoch train5000 would likely be several hours.
- Colab T4 or another CUDA machine may be preferable for a larger LoRA run, but
  the Mac can support smaller pilots and possibly overnight-scale runs.

Next recommended Phase 3 step:

- Run a slightly longer controlled LoRA pilot, such as train400 for 5-8 epochs
  or train1000 for 2-3 epochs, before committing to full train5000 LoRA.

## 2026-10-13 — DINOv3 LoRA + FCOS train5000 pilot

Completed the controlled ForestPersons DINOv3 + LoRA + FCOS train5000
experiment for the Friday meeting preparation.

Scope:

- Dataset: existing ForestPersons train5000 manifest only, not the full
  downloaded dataset.
- Validation: existing val600 manifest.
- Backbone: `facebook/dinov3-vits16-pretrain-lvd1689m`.
- Original DINOv3 weights frozen.
- Trainable parameters:
  - LoRA adapters on q/v attention projections in all 12 transformer layers:
    73,728 parameters.
  - Existing FCOS-style head: 524,646 parameters.
  - Total trainable: 598,374 parameters.
- LoRA configuration: rank 4, alpha 16, dropout 0.05.
- FCOS initialization: loaded from
  `outputs/dinov3_detector/head_v3_fcos_train5000_seed20261012/dinov3_head.pt`.
- LoRA initialization: fresh standard initialization, not train400 pilot
  weights.
- Training: 2 epochs on MPS, batch size 1, gradient accumulation 4, seed
  20261012.

Outputs:

- Experiment directory:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/`.
- Checkpoint:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/dinov3_lora_fcos.pt`.
- Training history:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/train_history.json`.
- Training summary:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/summary.json`.
- Training log:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/train.log`.
- Evaluation summary:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/eval_val600/summary.json`.

Training results:

| Epoch | Images | Optimizer steps | Loss | Classification | Box | Centerness | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5,000 | 1,250 | 0.62687 | 0.000637 | 0.016233 | 0.593770 | 5,751.02 |
| 2 | 5,000 | 2,500 | 0.62129 | 0.000613 | 0.014137 | 0.592403 | 6,171.96 |

Training stability:

- LoRA gradients were nonzero for 48/48 LoRA tensors in both epochs.
- FCOS head gradients were nonzero for 18/18 head tensors in both epochs.
- Total training runtime: 11,923.15 seconds, about 3.31 hours.
- Peak observed MPS driver allocation: 11,404,902,400 bytes, about 10.62 GiB.
- No non-finite loss or MPS memory failure was observed.

Val600 evaluation:

- Script: `scripts/evaluate_forestpersons_framework.py`.
- Detector mode: `dinov3_lora`.
- Device: MPS.
- End-to-end evaluation runtime: 269.54 seconds for 600 images,
  0.449 seconds/image.

COCO metrics on selected val600 subset:

| Model | AP | AP50 | AP75 | AR@100 |
| --- | ---: | ---: | ---: | ---: |
| Frozen DINOv3 + FCOS train5000 | 0.3113 | 0.7564 | 0.1738 | 0.4368 |
| DINOv3 LoRA + FCOS train400 e2 | 0.3334 | 0.7893 | 0.2211 | 0.4622 |
| DINOv3 LoRA + FCOS train5000 e2 | 0.3587 | 0.8139 | 0.2379 | 0.4704 |
| YOLO11s fine-tuned train5000 | 0.5541 | 0.8941 | 0.5687 | 0.6339 |

Custom metrics at confidence 0.60:

| Model | Recall | Precision | FP/image | R@20 | R@40 | R@70 | R@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Frozen DINOv3 + FCOS train5000 | 0.7784 | 0.7127 | 0.3917 | 0.5632 | 0.7235 | 0.8601 | 0.9245 |
| DINOv3 LoRA + FCOS train400 e2 | 0.8011 | 0.7643 | 0.3083 | 0.5747 | 0.7706 | 0.8860 | 0.9340 |
| DINOv3 LoRA + FCOS train5000 e2 | 0.8158 | 0.7833 | 0.2817 | 0.6149 | 0.7588 | 0.8912 | 0.9575 |
| YOLO11s fine-tuned train5000 | 0.9039 | 0.7650 | 0.3467 | 0.7701 | 0.8765 | 0.9741 | 0.9717 |

Matched false-positive budget:

- At target FP/image 0.425, the LoRA train5000 run selected confidence 0.55:
  - Recall: 0.8465.
  - Precision: 0.7172.
  - FP/image: 0.4167.
  - R@20: 0.6667.
  - R@40: 0.8059.
  - R@70: 0.9171.
  - R@100: 0.9623.

Interpretation:

- LoRA train5000 improved over the frozen DINOv3 + FCOS train5000 baseline on
  AP, AP50, AP75, AR@100, overall recall, FP/image at confidence 0.60, and
  low-visibility recall.
- Recall@20 increased from 0.5632 for frozen DINOv3 + FCOS to 0.6149 at
  confidence 0.60, and to 0.6667 at the matched 0.425 FP/image budget.
- YOLO11s fine-tuned train5000 remains stronger overall, especially AP and
  Recall@20.
- This is not a fully matched protocol comparison:
  - DINOv3 LoRA adapts a frozen self-supervised backbone with a loaded FCOS head.
  - YOLO11s was fine-tuned end-to-end.
  - All reported values are on the selected val600 pilot subset, not the
    official full ForestPersons validation benchmark.

Recommended next step:

- Use the train5000 LoRA result as the primary DINOv3 Phase 3 finding for the
  Friday discussion, then consider either additional LoRA epochs or a YOLO11s
  proposal + DINOv3 re-scoring hybrid focused on visibility 20/40 recall.

## 2026-10-13 — EfficientAD feasibility re-check

Goal:

- Revisit Davide's Phase 2 anomaly-baseline requirement for EfficientAD after
  RX, DINOv3 patch-kNN, and detector experiments were completed.
- Prioritize scientific validity over producing a weak numerical result.

What was inspected:

- ForestPersons official COCO annotations:
  `data/annotations/train.json`, `val.json`, and `test.json`.
- Existing subset manifests:
  `outputs/subsets/forestpersons_train_5000_seed20261012_manifest_proposal.json`
  and `outputs/subsets/forestpersons_val_600_seed20261010_manifest.json`.
- Existing RX and DINOv3 patch-kNN anomaly protocols.
- Local `.venv-dinov3` package availability.

Verified dataset facts:

| Split/subset | Images | Annotations | Annotation-free images |
| --- | ---: | ---: | ---: |
| Official train | 67,686 | 145,816 | 13 |
| Official val | 18,243 | 37,395 | 0 |
| Official test | 10,553 | 20,867 | 7 |
| train5000 | 5,000 | 6,415 | 0 |
| val600 | 600 | 750 | 0 |

EfficientAD decision:

- No EfficientAD pilot was trained.
- Reason:
  - Standard EfficientAD needs a normal-only training set.
  - train5000 contains zero annotation-free images.
  - The official train split contains only 13 annotation-free images out of
    67,686 images.
  - COCO-style absence of annotations is not a verified guarantee that a frame
    is person-free; those frames may be unlabeled edge cases.
- Therefore a standard normal-image EfficientAD protocol is not scientifically
  valid with the current ForestPersons subsets.

Environment notes:

- `anomalib`, `lightning`, and `pytorch_lightning` are not installed in
  `.venv-dinov3`.
- `torch` 2.9.0 and `torchvision` 0.24.0 are available.
- Preferred future implementation path, if needed, is Anomalib EfficientAD in a
  separate isolated environment.

Artifacts:

- Feasibility script:
  `scripts/analyze_efficientad_feasibility.py`.
- Summary JSON:
  `outputs/efficientad_feasibility/forestpersons_20261013/summary.json`.
- Markdown report:
  `outputs/efficientad_feasibility/forestpersons_20261013/efficientad_feasibility_report.md`.
- Registry updated:
  `docs/experiment_registry/experiments.csv`.

Recommended valid alternative:

- Build a masked-background/crop dataset from train images, excluding annotated
  person boxes with a safety margin.
- Treat that as a masked-background EfficientAD adaptation, not as a standard
  normal-image EfficientAD baseline.
- Compare it only with RX and DINOv3 patch-kNN using patch/heatmap AUROC and AP
  unless a fixed heatmap-to-box proposal method is defined before evaluation.

## 2026-10-13 — DINOv3 ViT-L web-vs-satellite feasibility smoke

Goal:

- Test whether a controlled web-pretrained versus satellite-pretrained DINOv3
  comparison is feasible while controlling architecture size.
- Use ViT-L/16 for both models:
  - Web: `facebook/dinov3-vitl16-pretrain-lvd1689m`.
  - Satellite: `facebook/dinov3-vitl16-pretrain-sat493m`.
- Do not train a detector and do not modify existing ViT-S checkpoints.

Implementation:

- Added `scripts/benchmark_dinov3_vitl_feasibility.py`.
- Added tests in `tests/test_dinov3_vitl_feasibility.py`.
- Saved report:
  `docs/reports/dinov3_vitl_web_sat_feasibility_2026-10-13.md`.
- Saved machine-readable summary:
  `outputs/dinov3_vitl_feasibility/web_vs_sat_val10_short336_20261013/summary.json`.

Access and checkpoint facts:

- Both Hugging Face repositories are public but gated with manual access.
- Local authenticated access was available; no licensing or authentication
  restriction was bypassed.
- Config/preprocessor files and model weights were accessible.
- Each ViT-L checkpoint has a `model.safetensors` file of 1,212,559,808 bytes,
  about 1.13 GiB.
- Both checkpoints together require about 2.26 GiB of cached weights.
- Both configs are architecture matched:
  - hidden size 1024.
  - 24 transformer layers.
  - 16 attention heads.
  - patch size 16.

Smoke protocol:

- Device: MPS.
- Images: first 10 images from
  `outputs/subsets/forestpersons_val_600_seed20261010_manifest.json`.
- Initial forward: one image, short side 224.
- Benchmark forward: 10 images, short side 336.
- Backward smoke: one image, short side 224, rank-4 q/v LoRA plus a ViT-L FCOS
  head. No optimizer step was run.

Results:

| Model | Load time | Forward short336 total | Seconds/image | Peak observed MPS driver memory | Backward short224 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web ViT-L | 94.21 s | 3.65 s | 0.365 s | 2.41 GiB | 1.64 s |
| Satellite ViT-L | 391.74 s | 3.37 s | 0.337 s | 2.41 GiB | 0.32 s |

Feature shapes:

- Short side 224 on a 1920 x 1080 image resized to 400 x 224 produced
  14 x 25 x 1024 features.
- Short side 336 on a 1920 x 1080 image resized to 592 x 336 produced
  21 x 37 x 1024 features.
- Short side 336 on a 2288 x 1080 image resized to 704 x 336 produced
  21 x 44 x 1024 features.

Detector compatibility:

- Existing ViT-S FCOS/LoRA checkpoints are not compatible with ViT-L because the
  feature dimension changes from 384 to 1024.
- ViT-L needs `DINOv3FCOSHead(input_dim=1024)`.
- Rank-4 q/v LoRA across 24 ViT-L layers has 393,216 trainable LoRA parameters.
- ViT-L FCOS head has 627,046 trainable parameters.
- Total trainable parameters for ViT-L LoRA + FCOS would be about 1,020,262.
- Existing ViT-S feature caches cannot be reused.

Interpretation:

- Reduced-resolution ViT-L forward inference is feasible on the Mac M4 MPS.
- A one-image ViT-L LoRA + FCOS backward smoke is feasible at short side 224.
- This does not yet prove that the canonical short-side-672 LoRA training setup
  is feasible for train400, because token count and attention cost grow sharply
  with resolution.
- No AP, recall, or detector metrics were produced.

Recommended next action:

1. Run a 5-10 image ViT-L LoRA + FCOS training smoke at short side 336.
2. If stable, run a 20-50 image smoke at short side 672.
3. Only then consider a matched train400 experiment comparing web ViT-L and
   satellite ViT-L with identical training budget and val600 evaluation.

## 2026-10-13 — DINOv3 ViT-L LoRA + FCOS training smoke

Goal:

- Test whether matched LoRA + FCOS detector training is feasible for the
  official DINOv3 ViT-L web and satellite checkpoints.
- Preserve all existing ViT-S checkpoints/results.
- Do not start train400 or train5000.

Code changes:

- Parameterized `src/forestpersons/dinov3_lora.py` with optional `model_id`.
- LoRA checkpoints now save `backbone_model_id` and `head_input_dim`, allowing
  ViT-L checkpoints to load with the correct 1024-dimensional FCOS head.
- Added `--model-id` and `--head-init-seed` to
  `scripts/train_dinov3_lora_fcos.py`.
- Added `--short-side` to `scripts/evaluate_forestpersons_framework.py` for
  online LoRA evaluation.
- Added report:
  `docs/reports/dinov3_vitl_lora_fcos_training_smoke_2026-10-13.md`.

Matched short-side-336 smoke:

- Models:
  - `facebook/dinov3-vitl16-pretrain-lvd1689m`.
  - `facebook/dinov3-vitl16-pretrain-sat493m`.
- Train images: first 10 from
  `outputs/subsets/forestpersons_train_400_seed20261011_manifest_proposal.json`.
- Epochs: 1.
- Batch size: 1.
- Gradient accumulation: 4.
- Seed: 20261013.
- Head init seed: 20261013.
- Head initialization: random and matched; no ViT-S head weights reused.
- LoRA: rank 4, alpha 16, dropout 0.05 on q/v attention projections.
- Optimizer/loss settings: same as the existing LoRA FCOS script.

Results:

| Model | Images | Optimizer steps | Loss | Cls | Box | Centerness | Seconds | Peak MPS driver memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Web ViT-L | 10 | 3 | 1.1591 | 0.02235 | 0.19944 | 0.73783 | 9.76 | 7.21 GiB |
| Satellite ViT-L | 10 | 3 | 1.1571 | 0.02247 | 0.20198 | 0.73071 | 8.47 | 7.21 GiB |

Gradient and parameter checks:

- Both models had nonzero gradients for 96/96 trainable LoRA tensors and 18/18
  FCOS head tensors.
- Trainable LoRA parameters: 393,216.
- Trainable ViT-L FCOS head parameters: 627,046.
- Total trainable parameters: 1,020,262.
- Total parameters including frozen backbone: 304,149,862.

Evaluation sanity check:

- Each short-336 checkpoint was loaded by the canonical evaluation framework.
- Evaluated on the first 5 images from val600 at short side 336.
- This is a pipeline sanity check only; AP/recall are not meaningful because the
  heads were trained on only 10 images for one epoch.

| Model | Val images | GT | Raw predictions | End-to-end sec/image |
| --- | ---: | ---: | ---: | ---: |
| Web ViT-L smoke | 5 | 6 | 1,500 | 0.385 |
| Satellite ViT-L smoke | 5 | 6 | 1,500 | 0.364 |

Short-side-672 attempt:

- After both short-336 runs succeeded, attempted web ViT-L on 20 train images at
  short side 672.
- Result: failed before the first epoch completed with MPS out-of-memory:
  `MPS allocated: 19.36 GiB`, `other allocations: 626.77 MiB`,
  `max allowed: 20.13 GiB`; attempted allocation was about 607.55 MiB.
- Satellite short-side-672 was not attempted after the web run failed.
- No MPS high-watermark override was used.

Artifacts:

- Web short-336 checkpoint:
  `outputs/dinov3_vitl_lora_smoke/web_vitl_train10_short336_seed20261013/dinov3_lora_fcos.pt`.
- Satellite short-336 checkpoint:
  `outputs/dinov3_vitl_lora_smoke/sat_vitl_train10_short336_seed20261013/dinov3_lora_fcos.pt`.
- Web sanity evaluation:
  `outputs/dinov3_vitl_lora_smoke/web_vitl_train10_short336_seed20261013/eval_val5_sanity/summary.json`.
- Satellite sanity evaluation:
  `outputs/dinov3_vitl_lora_smoke/sat_vitl_train10_short336_seed20261013/eval_val5_sanity/summary.json`.
- Short-672 failure log:
  `outputs/dinov3_vitl_lora_smoke_web_train20_short672.log`.

Conclusion:

- ViT-L web-vs-satellite LoRA + FCOS training is feasible on this Mac only at
  reduced resolution in the tested setup.
- Canonical short-side-672 ViT-L LoRA training is blocked by MPS memory pressure
  on the M4 16 GB machine.
- A fair next experiment is either:
  1. a reduced-resolution train400 comparison at short side 336, clearly labeled
     as not directly matched to ViT-S short-side-672 results; or
  2. move the short-side-672 ViT-L comparison to a CUDA machine with more GPU
     memory.

## DINOv3 ViT-L Web vs Satellite Train400 Short-Side-336 Pilot

Completed a controlled reduced-resolution train400 comparison between the two
official ViT-L/16 DINOv3 checkpoints:

- Web: `facebook/dinov3-vitl16-pretrain-lvd1689m`.
- Satellite: `facebook/dinov3-vitl16-pretrain-sat493m`.

Matched protocol:

- Existing ForestPersons train400 subset and val600 subset.
- Short side 336.
- 2 epochs.
- Batch size 1.
- Gradient accumulation 4.
- Seed 20261013.
- Random matched FCOS head initialization with `--head-init-seed 20261013`.
- LoRA rank 4, alpha 16, dropout 0.05 on q/v attention projections in all 24
  ViT-L transformer layers.
- Frozen original DINOv3 backbone weights.
- Trainable parameters: 1,020,262 total; 393,216 LoRA and 627,046 FCOS head.

Training completed on MPS for both models:

| Model | Epoch 1 loss | Epoch 2 loss | Optimizer steps | Total time | Peak MPS driver memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| Web ViT-L | 0.9464 | 0.7823 | 200 | 640.4 s | 7.26 GiB |
| Satellite ViT-L | 0.9879 | 0.8291 | 200 | 635.2 s | 7.26 GiB |

Val600 results using the canonical evaluation framework:

| Model | AP | AP50 | AP75 | AR@100 | Closest FP/image | Recall | Precision | R20 | R40 | R70 | R100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Web ViT-L | 0.1409 | 0.4562 | 0.0332 | 0.2987 | 0.3867 | 0.4379 | 0.5857 | 0.2586 | 0.3412 | 0.4870 | 0.6179 |
| Satellite ViT-L | 0.0656 | 0.2745 | 0.0085 | 0.2435 | 0.4033 | 0.3057 | 0.4862 | 0.1322 | 0.2176 | 0.3472 | 0.4811 |

Interpretation:

- In this reduced-resolution train400 setting, web ViT-L outperformed satellite
  ViT-L across AP, AP50, AP75, AR@100, matched-FP recall, and low-visibility
  recall.
- This is not enough to conclude that web pretraining is intrinsically better:
  the pilot uses short-side 336, only 400 training images, 2 epochs, and random
  FCOS heads. ForestPersons RGB UAV imagery may also be closer to the web
  checkpoint's pretraining domain than to the satellite checkpoint's domain.
- Short-side-672 ViT-L training remains blocked on the 16 GB Mac because the
  previous bounded smoke test hit MPS out-of-memory.

Artifacts:

- Web checkpoint:
  `outputs/dinov3_vitl_lora_train400/web_vitl_short336_seed20261013_e2/dinov3_lora_fcos.pt`.
- Satellite checkpoint:
  `outputs/dinov3_vitl_lora_train400/sat_vitl_short336_seed20261013_e2/dinov3_lora_fcos.pt`.
- Comparison CSV:
  `outputs/dinov3_vitl_lora_train400/comparison_short336_seed20261013/summary_metrics.csv`.
- Report:
  `docs/reports/dinov3_vitl_web_sat_train400_short336_2026-10-13.md`.

## DINOv3 ViT-S LoRA Lightweight FPN FCOS Implementation

Implemented and smoke-tested a lightweight multi-scale FCOS-style head for the
existing DINOv3 ViT-S + LoRA pipeline. No full training was started.

Sanity checks:

- Reviewed the existing single-scale FCOS box scaling, assignment, loss, and
  decoding path.
- No verified coordinate-scaling bug was found.
- Existing code already uses separate `scale_x` and `scale_y` when converting
  between original and resized image coordinates.

New implementation:

- Added `DINOv3FPNFCOSHead` to `src/forestpersons/dinov3_detector.py`.
- Added `build_fpn_fcos_targets` for scale-aware FCOS target assignment.
- Added `decode_fpn_fcos_predictions` for joint multi-level decoding and NMS.
- Added `load_compatible_fcos_weights_into_fpn` to reuse compatible
  single-scale FCOS weights.
- Added bounded smoke script:
  `scripts/smoke_dinov3_lora_fpn_fcos.py`.
- Added tests:
  `tests/test_dinov3_fpn_fcos.py`.

Architecture:

- Fine level: DINO patch grid, stride 16.
- Medium level: pooled fine grid with lightweight adapter, stride 32.
- Coarse level: pooled medium grid with lightweight adapter, stride 64.
- Shared FCOS tower and prediction heads are applied across all levels.

Weight reuse from the existing best ViT-S LoRA + FCOS checkpoint:

- Reused: `proj.*`, `shared.*`, `classification.*`, `box.*`, and
  `centerness.*`.
- Newly initialized: `pyramid_adapters.medium.*` and
  `pyramid_adapters.coarse.*`.

MPS smoke test:

- Checkpoint:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/dinov3_lora_fcos.pt`.
- Images: 2 real train400 images.
- Short side: 672.
- Runtime: 3.32 seconds.
- Peak observed MPS driver memory: approximately 5.95 GB.
- Losses were finite.
- LoRA gradients were nonzero for 48/48 trainable tensors.
- FPN head gradients were nonzero for 26/26 trainable tensors.
- Smoke output:
  `outputs/dinov3_lora_fpn_fcos/smoke_train2_seed20261013/summary.json`.

Validation:

- Ran full test suite:
  `PYTHONPATH=$LOGXY_ARTIFACT_ROOT/src:$LOGXY_ARTIFACT_ROOT $LOGXY_ARTIFACT_ROOT/.venv-dinov3/bin/python -m pytest tests -q`
- Result: 53 tests passed.

Report:

- `docs/reports/dinov3_lora_fpn_fcos_implementation_2026-10-13.md`.

Next recommended step:

- After approval, run a bounded FPN training pilot and compare against the
  existing single-scale ViT-S LoRA + FCOS baseline using the same val600
  evaluation framework and matched FP/image budgets.

## DINOv3 ViT-S LoRA FPN FCOS Train400 Pilot

Completed the first bounded FPN FCOS training pilot. No train5000 or longer
training was started.

Configuration:

- Dataset: existing ForestPersons train400 subset.
- Evaluation: existing val600 subset.
- Resolution: short side 672.
- Epochs: 2.
- Batch size: 1.
- Gradient accumulation: 4.
- Seed: 20261013.
- Device: Apple MPS.
- Initialization checkpoint:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/dinov3_lora_fcos.pt`.

Initialization details:

- Loaded LoRA adapters from the trained single-scale LoRA + FCOS checkpoint.
- Reused compatible FCOS head weights: `proj.*`, `shared.*`,
  `classification.*`, `box.*`, and `centerness.*`.
- Newly initialized: `pyramid_adapters.medium.*` and
  `pyramid_adapters.coarse.*`.

Training:

| Epoch | Loss | Cls | Box | Centerness | Positive cells | Optimizer steps | Seconds | MPS driver memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.2371 | 0.0109 | 0.1317 | 0.9628 | 4,245 | 100 | 569.0 | 10.56 GiB |
| 2 | 1.0790 | 0.0048 | 0.0712 | 0.9319 | 4,245 | 200 | 435.2 | 10.56 GiB |

Total runtime: 1004.4 seconds, approximately 16.7 minutes. No MPS out-of-memory
error occurred.

Val600 comparison at the best evaluated threshold with FP/image <= 0.425:

| Model | AP | AP50 | AP75 | AR@100 | Conf | Recall | Precision | FP/image | R20 | R40 | R70 | R100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-scale LoRA + FCOS baseline | 0.3587 | 0.8139 | 0.2379 | 0.4704 | 0.55 | 0.8465 | 0.7172 | 0.4167 | 0.6667 | 0.8059 | 0.9171 | 0.9623 |
| FPN LoRA + FCOS train400 pilot | 0.3062 | 0.7836 | 0.1622 | 0.4579 | 0.60 | 0.8024 | 0.7365 | 0.3583 | 0.6149 | 0.7471 | 0.8964 | 0.9151 |

Conclusion:

- The FPN pilot trained successfully and was memory-feasible.
- It did not improve AP75, matched-FP recall, or 20% visibility recall.
- The existing single-scale ViT-S LoRA + FCOS detector remains the stronger
  DINOv3 detector.
- Do not scale this exact FPN setup to train5000 before inspecting level usage,
  false positives, and the assignment/loss balance.

Artifacts:

- Checkpoint:
  `outputs/dinov3_lora_fpn_fcos/train400_seed20261013_r4_qv_from_lora5k_e2/dinov3_lora_fcos.pt`.
- Training summary:
  `outputs/dinov3_lora_fpn_fcos/train400_seed20261013_r4_qv_from_lora5k_e2/summary.json`.
- Evaluation summary:
  `outputs/dinov3_lora_fpn_fcos/train400_seed20261013_r4_qv_from_lora5k_e2/eval_val600/summary.json`.
- Report:
  `docs/reports/dinov3_lora_fpn_fcos_train400_pilot_2026-10-13.md`.

## DINOv3 ViT-S LoRA FCOS Localization and Assignment Audit

Completed a read-only audit of the current single-scale DINOv3 ViT-S + LoRA +
FCOS detector. No implementation change, training, inference, or checkpoint
modification was performed.

Findings:

- Current box regression uses `SmoothL1Loss(log1p(softplus(pred_distance)),
  log1p(target_distance), beta=0.25)`.
- The current loss is not IoU, GIoU, DIoU, or CIoU.
- Positive assignment uses the stride-16 DINO patch grid, center sampling with
  radius 24 resized pixels, smaller-area conflict resolution, and center
  fallback if no positive cell exists.
- Train5000 assignment audit:
  - 6,431 GT annotations.
  - 50,600 positive cells.
  - 7 center fallbacks.
  - 121 multi-GT overwrites.
  - All GT annotations received at least one positive.
- 20%-visibility people receive fewer positives on average:
  - Visibility 20: 7.10 positives/GT.
  - Visibility 40: 7.77 positives/GT.
  - Visibility 70: 8.25 positives/GT.
  - Visibility 100: 8.29 positives/GT.
- No confirmed correctness bug was found in coordinate scaling, assignment, or
  decoding.

Recommendation:

- Do not change architecture next.
- Run one controlled single-scale experiment adding an IoU-family localization
  term, preferably `SmoothL1 distance loss + lambda_iou * (1 - GIoU)`, while
  keeping data, initialization, optimizer, resolution, LoRA configuration, and
  training budget matched to the existing baseline.
- Primary success target: improve AP75 above 0.2379 without reducing recall at
  FP/image <= 0.425 below 0.8465 or 20%-visibility recall below 0.6667.

Report:

- `docs/reports/dinov3_lora_fcos_localization_assignment_audit_2026-10-13.md`.

## DINOv3 ViT-S LoRA FCOS GIoU Localization Loss Pilot

Implemented and tested an optional GIoU localization term for the existing
single-scale DINOv3 ViT-S + LoRA + FCOS training path.

Implementation:

- Added configurable `--giou-loss-weight` to
  `scripts/train_dinov3_lora_fcos.py`.
- The default `lambda_iou = 0` preserves the previous Smooth L1-only behavior.
- New box objective:
  `smooth_l1_log_distance_loss + lambda_iou * (1 - GIoU)`.
- Predicted and target FCOS L/T/R/B distances are decoded into centered boxes
  in the same distance coordinate system before GIoU is computed.
- Training history now logs Smooth L1 and GIoU box components separately.
- Added focused unit tests in `tests/test_fcos_giou_loss.py`.

Smoke test:

- 2-image MPS forward/backward smoke with `lambda_iou = 1` completed.
- Loss was finite.
- LoRA gradients: 48/48 nonzero.
- Head gradients: 18/18 nonzero.
- Peak MPS driver memory: approximately 5.52 GiB.

Controlled train400 comparison:

- Dataset: existing ForestPersons train400 subset.
- Evaluation: existing val600 subset.
- Resolution: short side 672.
- Epochs: 2.
- Seed: 20261013.
- Device: Apple MPS.
- Both runs initialized from:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/dinov3_lora_fcos.pt`.

Training:

| Run | Lambda | Epoch 2 loss | Epoch 2 Smooth L1 | Epoch 2 GIoU | Runtime | Peak MPS driver memory |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train400 continuation | 0 | 0.6101 | 0.0100 | 0.0000 | 854.3 s | 10.62 GiB |
| Train400 continuation | 1 | 0.9028 | 0.0109 | 0.1452 | 936.4 s | 10.53 GiB |

Val600 results at the best evaluated threshold with FP/image <= 0.425:

| Model | AP | AP50 | AP75 | AR@100 | Conf | Recall | Precision | FP/image | R20 | R40 | R70 | R100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Single-scale LoRA + FCOS train5000 reference | 0.3587 | 0.8139 | 0.2379 | 0.4704 | 0.55 | 0.8465 | 0.7172 | 0.4167 | 0.6667 | 0.8059 | 0.9171 | 0.9623 |
| Train400 continuation, lambda=0 | 0.3495 | 0.8117 | 0.2326 | 0.4657 | 0.60 | 0.8171 | 0.7574 | 0.3267 | 0.6092 | 0.7765 | 0.8912 | 0.9528 |
| Train400 continuation, lambda=1 | 0.3516 | 0.8125 | 0.2321 | 0.4685 | 0.60 | 0.8198 | 0.7599 | 0.3233 | 0.6322 | 0.7706 | 0.8860 | 0.9528 |

Conclusion:

- GIoU `lambda_iou = 1` slightly improved AP, AR@100, matched-FP recall,
  precision, and 20%-visibility recall relative to the matched lambda=0
  continuation.
- It did not improve AP75; AP75 changed from 0.2326 to 0.2321.
- Because AP75/localization was the primary target, this is not a clear
  improvement and should not replace the current train5000 LoRA baseline.
- Do not scale this exact GIoU configuration to train5000 unless the next goal
  explicitly prioritizes low-visibility recall over localization precision.

Artifacts:

- Report:
  `docs/reports/dinov3_lora_fcos_giou_train400_comparison_2026-10-13.md`.
- Comparison CSV:
  `outputs/dinov3_lora_giou/train400_lambda_comparison_seed20261013.csv`.
- Lambda 0 output:
  `outputs/dinov3_lora_giou/train400_lambda0_seed20261013_from_lora5k_e2`.
- Lambda 1 output:
  `outputs/dinov3_lora_giou/train400_lambda1_seed20261013_from_lora5k_e2`.

## DINOv3 ViT-S LoRA FCOS Candidate Failure Analysis

Completed a read-only diagnostic analysis of the best existing DINOv3 ViT-S +
LoRA + single-scale FCOS train5000 checkpoint on val600.

No training, downloads, checkpoint changes, or new model inference were
performed. The analysis reused saved post-NMS COCO prediction files.

Important limitation:

- Saved predictions are post-NMS and contain only final combined scores.
- Pre-NMS candidates, raw classification logits, and raw centerness logits are
  unavailable.
- Therefore, NMS suppression and separate class-vs-centerness suppression cannot
  be proven from these artifacts.

Operating points:

- DINOv3 LoRA + FCOS: confidence 0.55, IoU 0.50, FP/image 0.4167.
- YOLO11s fine-tuned: confidence 0.05, IoU 0.50, FP/image 0.3467.

Overall candidate quality:

| Model | Post-NMS predictions | Detected | Best IoU >= 0.50 | Best IoU >= 0.75 | Mean best IoU | Median best IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DINOv3 LoRA + FCOS | 46,586 | 634/749 | 690/749 | 309/749 | 0.705 | 0.727 |
| YOLO11s fine-tuned | 2,622 | 677/749 | 713/749 | 501/749 | 0.781 | 0.824 |

DINOv3 miss categories at confidence 0.55:

| Category | Count |
| --- | ---: |
| Detected | 634 |
| Candidate overlaps but IoU < 0.50 | 59 |
| Candidate IoU >= 0.50 but confidence < 0.55 | 56 |
| No meaningful surviving candidate | 0 |

Visibility findings:

| Visibility | GT | Detected | Missed | Localization miss | Confidence miss | Mean best confidence |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 174 | 116 | 58 | 32 | 26 | 0.583 |
| 40 | 170 | 137 | 33 | 19 | 14 | 0.656 |
| 70 | 193 | 177 | 16 | 4 | 12 | 0.718 |
| 100 | 212 | 204 | 8 | 4 | 4 | 0.770 |

Conclusion:

- DINOv3 usually has a surviving post-NMS candidate near each person.
- The main failures are split between localization below IoU 0.50 and low
  confidence despite IoU >= 0.50.
- 20%-visibility people account for the largest remaining miss group.
- YOLO remains better localized, with many more best candidates above IoU 0.75.

Recommended next experiment:

- Run a controlled scoring/centerness diagnostic before changing architecture:
  save pre-NMS DINOv3 FCOS candidates with separate class score, centerness
  score, decoded box, and final score; compare fixed scoring formulas using a
  training-derived calibration split; then evaluate the locked rule on val600 at
  FP/image <= 0.425.

Artifacts:

- Report:
  `docs/reports/dinov3_lora_fcos_val600_candidate_failure_analysis_2026-10-13.md`.
- Script:
  `scripts/analyze_lora_candidate_failures.py`.
- Output directory:
  `outputs/error_analysis/dinov3_lora_candidate_failures_val600_20261013`.

## DINOv3 ViT-S LoRA FCOS Classification/Centerness Scoring Diagnostic

Completed a controlled scoring diagnostic for the best DINOv3 ViT-S + LoRA +
single-scale FCOS checkpoint. No training, downloads, or checkpoint changes were
performed.

Current FCOS inference score:

```text
score = sqrt(class_score * centerness_score)
```

The decoder filters by score, keeps top 300 candidates per image, decodes boxes,
and applies NMS at IoU 0.50.

Pre-NMS candidate export:

| Split | Images | Candidates | Runtime | Seconds/image | File size |
| --- | ---: | ---: | ---: | ---: | ---: |
| train400 calibration | 400 | 1,281,168 | 213.2 s | 0.533 | 64 MiB |
| val600 | 600 | 1,917,636 | 310.6 s | 0.518 | 96 MiB |

Calibration:

- Used existing train400 only, with zero overlap with val600.
- Tested fixed formulas:
  - `sqrt(class_score * centerness_score)`.
  - `class_score`.
  - `class_score * centerness_score^0.5`.
  - `class_score * centerness_score`.
- Selection criterion: highest recall under FP/image <= 0.425.

Calibration selected:

| Rule | Threshold | Recall | Precision | FP/image | R20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Current rule | 0.55 | 0.9219 | 0.7732 | 0.3550 | 0.8036 |
| Selected class-only rule | 0.50 | 0.9352 | 0.7519 | 0.4050 | 0.8571 |

Val600 locked evaluation:

| Rule | Threshold | AP | AP50 | AP75 | AR@100 | Recall | Precision | FP/image | R20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Current rule | 0.55 | 0.3587 | 0.8139 | 0.2379 | 0.4704 | 0.8465 | 0.7172 | 0.4167 | 0.6667 |
| Calibrated class-only rule | 0.50 | 0.3564 | 0.8213 | 0.2299 | 0.4689 | 0.8531 | 0.6733 | 0.5167 | 0.6724 |

Result:

- The calibrated class-only rule recovered 5 additional true positives and 1
  additional 20%-visibility true positive.
- It also added 60 false positives and exceeded the target FP/image budget on
  val600.
- AP, AP75, and AR@100 did not improve.
- Under the val600 FP budget, alternative formulas did not produce a meaningful
  20%-visibility recall improvement over the current rule.

Conclusion:

- Do not replace the current FCOS score with class-only scoring.
- Centerness suppression is not the dominant bottleneck at the accepted
  FP/image operating point.
- The next controlled experiment should focus on localization/assignment,
  especially increasing useful supervision for 20%-visibility and small persons.

Artifacts:

- Report:
  `docs/reports/dinov3_lora_fcos_scoring_calibration_2026-10-13.md`.
- Script:
  `scripts/analyze_fcos_scoring_calibration.py`.
- Output directory:
  `outputs/dinov3_lora_scoring_diagnostic/train400_calib_val600_20261013`.

## DINOv3 ViT-S LoRA YOLO-Style DFL/IoU Head Implementation

Implemented a separate YOLO-inspired one-stage detection head for DINOv3
ViT-S/16 patch features without modifying the existing FCOS implementation or
checkpoints.

Key implementation details:

- New module: `src/forestpersons/dinov3_yolo.py`.
- New smoke script: `scripts/smoke_dinov3_lora_yolo_head.py`.
- Uses the existing DINOv3 ViT-S LoRA backbone checkpoint:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/dinov3_lora_fcos.pt`.
- New YOLO-style head is freshly initialized; no FCOS head weights are reused.
- Single stride-16 patch feature map only.
- Separate classification and regression branches.
- Distribution Focal Loss with default `reg_max=32`.
- IoU regression loss on decoded L/T/R/B boxes.
- Task-aligned positive assignment using class score and IoU.
- Original DINOv3 weights remain frozen; LoRA adapters and the new detection
  head are trainable for future experiments.

Smoke test:

- Command:
  `PYTHONPATH=src .venv-dinov3/bin/python scripts/smoke_dinov3_lora_yolo_head.py --output-dir outputs/dinov3_lora_yolo_head/smoke_train2_seed20261013 --max-images 2 --short-side 672 --device mps`
- Images: 2 real ForestPersons train400 images.
- Runtime: 4.24 s.
- Peak MPS driver memory: 5,922,734,080 bytes, about 5.52 GiB.
- Trainable parameters: 619,141 total; 73,728 LoRA and 545,413 YOLO head.
- Gradients: nonzero gradients observed for all 48 trainable LoRA tensors and
  all 18 trainable head tensors.
- Losses were finite. Initial classification loss is large because the YOLO
  BCE term is summed over stride-16 cells and normalized by positive target
  score; monitor this during train400.

Tests:

- Added focused tests in `tests/test_dinov3_yolo_head.py` for output shapes,
  DFL decoding/loss gradients, IoU loss, task-aligned assignment, tiny-box
  fallback, no-positive stability, and separate x/y coordinate scaling.
- Ran targeted tests:
  `PYTHONPATH=src .venv-dinov3/bin/python -m pytest tests/test_dinov3_yolo_head.py tests/test_dinov3_lora.py -q`
  with 15 tests passed.
- Ran full local test suite:
  `PYTHONPATH=src .venv-dinov3/bin/python -m pytest tests -q`
  with 66 tests passed.

Artifacts:

- Report:
  `docs/reports/dinov3_lora_yolo_head_implementation_2026-10-13.md`.
- Smoke output:
  `outputs/dinov3_lora_yolo_head/smoke_train2_seed20261013/summary.json`.
- Smoke head checkpoint:
  `outputs/dinov3_lora_yolo_head/smoke_train2_seed20261013/smoke_yolo_head.pt`.

Conclusion:

- The architecture is ready for a controlled train400 pilot on Mac MPS.
- Main limitation remains the single stride-16 feature map, which may limit
  small-person localization and AP75 despite better YOLO-style assignment/losses.

## DINOv3 ViT-S LoRA YOLO-Style Head Train400 Pilot

Completed the first controlled train400 pilot for the YOLO-style DFL/IoU head.
No train5000 training, dataset downloads, FCOS checkpoint changes, Faster R-CNN,
or Deformable DETR work was performed.

Training configuration:

- Dataset: existing ForestPersons train400 subset.
- Evaluation: existing val600 subset.
- Backbone: `facebook/dinov3-vits16-pretrain-lvd1689m`.
- Initialization:
  - DINOv3 LoRA weights loaded from the best existing ViT-S LoRA + FCOS
    train5000 checkpoint.
  - YOLO-style detection head freshly initialized.
  - FCOS head weights were intentionally not reused.
- Resolution: short-side 672.
- Epochs: 2.
- Batch size: 1.
- Gradient accumulation: 4.
- Seed: 20261013.
- Device: MPS.

Training diagnostics:

| Epoch | Loss | Classification | IoU | DFL | Positives/image | Optimizer steps | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 44.8272 | 36.6765 | 0.6439 | 2.2143 | 11.70 | 100 | 499.5 |
| 2 | 9.0459 | 3.3684 | 0.4191 | 1.6896 | 11.71 | 200 | 447.4 |

Stability:

- Non-finite losses: none.
- Center fallbacks: 0.
- Clipped target distances: 0.
- Multi-GT overwrites: 32 in epoch 1, 28 in epoch 2.
- Nonzero gradients in epoch 2: 48/48 LoRA tensors and 18/18 head tensors.
- Parameter update check:
  - First LoRA trainable tensor max absolute change: 0.0069.
  - First head trainable tensor max absolute change: 0.0395.
- Total runtime: 947.1 s, about 15.8 min.
- Peak MPS driver memory: 11,645,124,608 bytes, about 10.85 GiB.

Val600 metrics:

| Metric | Value |
| --- | ---: |
| AP@[0.50:0.95] | 0.1339 |
| AP50 | 0.5094 |
| AP75 | 0.0171 |
| AR@100 | 0.3198 |

Fixed confidence operating point, confidence 0.60:

| Metric | Value |
| --- | ---: |
| Recall | 0.3992 |
| Precision | 0.6308 |
| FP/image | 0.2917 |
| R20 | 0.3161 |
| R40 | 0.3706 |
| R70 | 0.4974 |
| R100 | 0.4009 |

Exploratory matched-FP result:

- The val600 confidence sweep selected threshold 0.60 for FP/image <= 0.425.
- Recall: 0.3992.
- Precision: 0.6308.
- FP/image: 0.2917.
- R20: 0.3161.
- This threshold selection is exploratory because it uses val600.

Comparison on val600:

| Model | AP | AP50 | AP75 | AR@100 | Recall at FP<=0.425 | Precision | FP/image | R20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| YOLO11s fine-tuned train5000 | 0.5541 | 0.8941 | 0.5687 | 0.6339 | 0.9039 | 0.7650 | 0.3467 | 0.7701 |
| DINOv3 LoRA + FCOS train5000 | 0.3587 | 0.8139 | 0.2379 | 0.4704 | 0.8465 | 0.7172 | 0.4167 | 0.6667 |
| DINOv3 LoRA + FCOS train400 | 0.3334 | 0.7893 | 0.2211 | 0.4622 | 0.8011 | 0.7643 | 0.3083 | 0.5747 |
| DINOv3 LoRA + YOLO-style train400 | 0.1339 | 0.5094 | 0.0171 | 0.3198 | 0.3992 | 0.6308 | 0.2917 | 0.3161 |

Conclusion:

- The YOLO-style head is technically functional and safe on the Mac for
  train400-scale pilots.
- It is not ready to scale to train5000 in this exact form.
- The main issue is not trainability but performance: AP75 and recall at the
  accepted FP/image budget are far below FCOS.
- Recommended next step is a targeted diagnostic/correction of YOLO confidence
  ranking and localization before any larger training run.
- Verification: `PYTHONPATH=src .venv-dinov3/bin/python -m pytest tests -q`
  passed 66 tests.

Artifacts:

- Script:
  `scripts/train_dinov3_lora_yolo_head.py`.
- Checkpoint:
  `outputs/dinov3_lora_yolo_head/train400_seed20261013_r4_qv_from_lora5k_e2/dinov3_lora_yolo.pt`.
- Training summary:
  `outputs/dinov3_lora_yolo_head/train400_seed20261013_r4_qv_from_lora5k_e2/summary.json`.
- Evaluation summary:
  `outputs/dinov3_lora_yolo_head/train400_seed20261013_r4_qv_from_lora5k_e2/eval_val600/summary.json`.
- Report:
  `docs/reports/dinov3_lora_yolo_head_train400_pilot_2026-10-13.md`.

## DINOv3 ViT-S LoRA YOLO-Style Head AP75 Diagnosis

Completed a read-only diagnosis of the poor AP75 from the YOLO-style train400
pilot. No retraining, checkpoint modification, architecture change, or dataset
download was performed.

Confirmed findings:

- No DFL bin, stride, coordinate scaling, or clipping bug was found.
- Training assignment produced meaningful positives and no clipped target
  distances.
- Saved post-NMS val600 predictions show:
  - 749 GT persons.
  - Mean best-candidate IoU: 0.627.
  - Median best-candidate IoU: 0.641.
  - GT with best candidate IoU >= 0.50: 89.05%.
  - GT with best candidate IoU >= 0.75: 9.88%.
  - Only 35.23% of GT with IoU >= 0.50 also had score >= 0.60.
- Visibility breakdown for best candidate IoU >= 0.75:
  - Visibility 20: 4.60%.
  - Visibility 40: 10.59%.
  - Visibility 70: 8.81%.
  - Visibility 100: 14.62%.
- Compared with DINOv3 LoRA + FCOS train5000:
  - FCOS best candidate IoU >= 0.75: 41.26%.
  - YOLO-style best candidate IoU >= 0.75: 9.88%.

Bounded pre-NMS check:

- Ran on the first 30 val600 images only; no training.
- GT persons: 33.
- Pre-NMS candidates with IoU >= 0.75 existed for 36.36% of GT.
- Post-NMS candidates with IoU >= 0.75 remained for only 3.03% of GT.
- 11 GT instances had a pre-NMS IoU >= 0.75 candidate that was lost after
  score-ranked NMS.

Conclusion:

- The immediate failure is localization-aware ranking, not a simple coordinate
  transform bug.
- The model can sometimes produce well-localized boxes before NMS, but class
  score alone does not rank them above worse overlapping boxes.
- Do not scale this exact YOLO-style head to train5000.
- Recommended next correction: add localization-aware scoring, for example a
  lightweight predicted-IoU/quality branch or a quality-focal/varifocal-style
  class target, then rank/NMS with `class_score * quality_score` in a new
  controlled train400 pilot.
- Verification: `PYTHONPATH=src .venv-dinov3/bin/python -m pytest tests -q`
  passed 66 tests.

Artifacts:

- Report:
  `docs/reports/dinov3_lora_yolo_head_ap75_diagnosis_2026-10-13.md`.
- Analysis script:
  `scripts/analyze_dinov3_yolo_head_failures.py`.
- Summary:
  `outputs/dinov3_lora_yolo_head/train400_seed20261013_r4_qv_from_lora5k_e2/error_analysis/summary.json`.
- Per-GT CSV:
  `outputs/dinov3_lora_yolo_head/train400_seed20261013_r4_qv_from_lora5k_e2/error_analysis/gt_best_candidate_analysis.csv`.
- Pre-NMS subset:
  `outputs/dinov3_lora_yolo_head/train400_seed20261013_r4_qv_from_lora5k_e2/error_analysis/pre_nms_subset30.json`.

## DINOv3 ViT-S LoRA YOLO-Style Quality Branch

Verified the NMS ranking failure and implemented an optional localization
quality branch for the YOLO-style DFL head. No train400/train5000 training was
run and no existing checkpoints were modified.

NMS verification on the same first 30 val600 images:

| Quantity | Count |
| --- | ---: |
| Images | 30 |
| GT persons | 33 |
| GT with pre-NMS best IoU >= 0.75 | 12 |
| Lost at confidence threshold | 0 |
| Lost at top-k | 0 |
| Lost at NMS | 12 |
| Kept after NMS | 0 |

This confirms the failure mechanism: class-score top-k preserved the good
candidates, but class-score-ranked NMS suppressed them with worse-localized
overlapping boxes that had higher class scores.

Implementation details:

- Updated `src/forestpersons/dinov3_yolo.py`.
- Added optional `include_quality` branch to `DINOv3YOLOHead`.
- Existing class-only behavior remains the default.
- Existing class-only YOLO-style checkpoints remain compatible.
- Quality target for positive cells is detached IoU between decoded prediction
  and assigned GT target.
- Background/unmatched quality target is zero.
- Quality loss is BCE-with-logits averaged over the grid.
- Optional inference mode uses:
  `score = class_score * predicted_quality`.
- Ground-truth IoU is not used during inference.

Updated scripts:

- `scripts/smoke_dinov3_lora_yolo_head.py`.
- `scripts/train_dinov3_lora_yolo_head.py`.
- `scripts/evaluate_forestpersons_framework.py`.

Quality smoke test:

- Command used `--include-quality --quality-loss-weight 1.0 --score-mode class_quality`.
- Images: 2 real train400 images.
- Runtime: 2.75 s.
- Peak MPS driver memory: 5,937,463,296 bytes, about 5.53 GiB.
- Trainable parameters:
  - LoRA: 73,728.
  - YOLO head + quality branch: 776,774.
  - Total: 850,502.
- Nonzero gradients:
  - LoRA: 48/48 tensors.
  - Head: 26/26 tensors.
- Quality loss after corrected normalization:
  - Image 1: 0.5512.
  - Image 2: 0.1825.
- No non-finite losses.

Tests:

- Added/updated tests for quality output shape, quality gradients, score
  ordering, NMS survivor changes, and class-only state-dict compatibility.
- Targeted test command:
  `PYTHONPATH=src .venv-dinov3/bin/python -m pytest tests/test_dinov3_yolo_head.py tests/test_detection_evaluation.py -q`
  passed 21 tests.
- Full test suite:
  `PYTHONPATH=src .venv-dinov3/bin/python -m pytest tests -q`
  passed 71 tests.

Conclusion:

- The quality-aware YOLO-style head is ready for a controlled train400 pilot.
- Recommended next pilot: same train400/val600 protocol as the previous
  YOLO-style run, but enable `--include-quality` and evaluate with both
  class-only and `class_quality` score modes.

Artifacts:

- Report:
  `docs/reports/dinov3_lora_yolo_quality_branch_implementation_2026-10-13.md`.
- NMS verification:
  `outputs/dinov3_lora_yolo_head/train400_seed20261013_r4_qv_from_lora5k_e2/error_analysis/nms_ranking_verification_subset30.json`.
- Smoke summary:
  `outputs/dinov3_lora_yolo_head/smoke_quality_train2_seed20261013_v2/summary.json`.

## DINOv3 ViT-S LoRA YOLO-Style Quality Branch Train400 Control

Completed the controlled train400 continuation experiment for the YOLO-style
quality branch. No train5000 training was run.

Setup:

- Both runs started from the original YOLO-style train400 checkpoint:
  `outputs/dinov3_lora_yolo_head/train400_seed20261013_r4_qv_from_lora5k_e2/dinov3_lora_yolo.pt`.
- Run A continued the class-only head for 2 additional epochs.
- Run B reused the same LoRA backbone and shared YOLO head weights, then added
  a freshly initialized quality branch for 2 additional epochs.
- Dataset: existing train400 subset.
- Evaluation: existing val600 subset.
- Resolution: short side 672.
- Batch size 1, gradient accumulation 4, seed 20261013, MPS.

Quality loss balance check:

- On a deterministic 50-image train400 diagnostic, raw full-grid BCE would have
  been 99.77% dominated by background negatives.
- Updated optional quality loss to use:
  `positive_mean_bce + quality_negative_weight * negative_mean_bce`.
- Existing class-only behavior remains backward-compatible when quality is not
  enabled.

Training:

| Run | Runtime | Optimizer steps | Peak MPS driver memory | Notes |
| --- | ---: | ---: | ---: | --- |
| A class-only continuation | 1185.4 s | 200 | 11,645,206,528 bytes | Finite losses; LoRA/head gradients nonzero |
| B quality branch | 912.2 s | 200 | 11,657,707,520 bytes | Finite losses; LoRA/head/quality gradients nonzero |

Val600 results:

| Model | Scoring | AP | AP50 | AP75 | AR@100 | Recall @ FP<=0.425 | FP/img | R20 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original YOLO train400 e2 | class | 0.1339 | 0.5094 | 0.0171 | 0.3198 | 0.3992 | 0.2917 | 0.3161 |
| Run A continue e2 | class | 0.1643 | 0.6128 | 0.0234 | 0.3446 | 0.5901 | 0.2967 | 0.3851 |
| Run B quality e2 | class | 0.1835 | 0.6597 | 0.0260 | 0.3366 | 0.6088 | 0.2633 | 0.4368 |
| Run B quality e2 | class * quality | 0.1870 | 0.6644 | 0.0287 | 0.3332 | 0.6542 | 0.3467 | 0.4598 |

NMS diagnostic on the same first 30 val600 images:

- Original class-only checkpoint: 12/12 high-IoU pre-NMS candidates were lost at
  NMS.
- Quality checkpoint with class scoring: 1/15 high-IoU candidates survived.
- Quality checkpoint with class*quality scoring: 1/15 high-IoU candidates
  survived.
- Predicted quality had positive but imperfect correlation with actual IoU:
  Pearson 0.2979 on quality-aware top-k candidates and 0.5303 on quality-aware
  NMS survivors.

Conclusion:

- The quality branch gives a modest real improvement over the original
  YOLO-style head and over class-only continuation.
- It does not substantially fix AP75 or the NMS/localization-ranking failure.
- Recommendation: do not scale this YOLO-style head to train5000 yet; return to
  the stronger FCOS line or test a more structural localization/ranking fix.

Artifacts:

- Report:
  `docs/reports/dinov3_lora_yolo_quality_branch_train400_control_2026-10-14.md`.
- Comparison CSV:
  `outputs/dinov3_lora_yolo_head/quality_branch_control_train400_continuation/val600_comparison.csv`.
- Quality balance diagnostic:
  `outputs/dinov3_lora_yolo_head/quality_branch_control_train400_continuation/quality_balance_train50.json`.

## DEIMv2 Feasibility Assessment

Completed a read-only feasibility assessment for DEIMv2 as the next
DETR-family/DINOv3 detector candidate. No DEIMv2 model was trained, no large
checkpoint was downloaded, and existing FCOS/YOLO code/results were not
modified.

Verified sources:

- Paper/arXiv: `https://arxiv.org/abs/2509.20787`.
- Official repository from arXiv metadata:
  `https://github.com/Intellindust-AI-Lab/DEIMv2`.
- Official Hugging Face checkpoints are public and not gated for inspected
  models:
  - `Intellindust/DEIMv2_DINOv3_S_COCO`, about 37.6 MiB.
  - `Intellindust/DEIMv2_DINOv3_L_COCO`, about 124.5 MiB.

Main findings:

- DEIMv2 is not just a simple head on our existing cached DINOv3 features. It
  uses `DINOv3STAs`, a Spatial Tuning Adapter, three feature levels, a
  HybridEncoder, a DEIM transformer decoder, 300 object queries, denoising
  queries, Hungarian matching, MAL/L1/GIoU/FGL/DDF losses, and COCO-style
  postprocessing.
- Official DEIMv2 S/M configs use distilled tiny ViT backbones, not our
  `facebook/dinov3-vits16-pretrain-lvd1689m`.
- The official DEIMv2 L config is the closest to our DINOv3 ViT-S/16 backbone:
  it uses `dinov3_vits16`, `interaction_indexes: [5, 8, 11]`, STA, and a
  224-dimensional detector feature space.
- Our existing Hugging Face DINOv3 LoRA adapters are not plug-and-play with
  DEIMv2 because DEIMv2's local DINOv3 implementation uses fused `qkv`
  attention layers, while our LoRA targets separate `q_proj`/`v_proj` modules.
- Official DEIMv2 training is CUDA-oriented and long-schedule. MPS training on
  the 16 GB Mac is unverified and risky, especially because the official code
  uses SyncBatchNorm, heavy augmentations, and CUDA-aware utilities.
- A faithful DEIMv2 experiment should reuse official components/checkpoints,
  preferably on CUDA, instead of rebuilding the architecture in our codebase.

Recommendation:

- Do not implement DEIMv2 from scratch inside the current DINOv3 FCOS code.
- If proceeding, prepare a separate CUDA/Colab-style official DEIMv2 smoke
  workflow using ForestPersons COCO exports.
- Start with inference on 10-30 val600 images using official
  `DEIMv2_DINOv3_L_COCO`, then attempt a tiny train400 CUDA smoke only if
  inference and one-class adaptation work.
- If CUDA access is limited, continue improving the proven DINOv3 LoRA + FCOS
  baseline instead.

Artifact:

- Report:
  `docs/reports/deimv2_forestpersons_feasibility_2026-10-14.md`.

## DINOv3 LoRA + FCOS Lightweight RoI Refiner

Implemented a separate lightweight second-stage RoI refinement head for the
best DINOv3 ViT-S + LoRA + single-scale FCOS checkpoint. No train400/train5000
training or val600 evaluation was run, and the original detector code path,
checkpoint, and metrics remain unchanged.

Implementation:

- Module: `src/forestpersons/dinov3_roi_refiner.py`.
- Smoke runner: `scripts/smoke_dinov3_roi_refiner.py`.
- Tests: `tests/test_dinov3_roi_refiner.py`.
- Source detector checkpoint:
  `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/dinov3_lora_fcos.pt`.
- The DINOv3 backbone, LoRA adapters, and FCOS head are frozen; only the new
  refiner is trainable.
- FCOS candidates are decoded before NMS in resized-image coordinates.
- RoIAlign uses the stride-16 DINOv3 patch map, 3x3 pooling,
  `spatial_scale=1/16`, `sampling_ratio=2`, and aligned coordinates.
- Proposal matching uses IoU >= 0.50 positives, IoU < 0.30 negatives, and
  ignores the interval between them.
- The refiner predicts a person/quality score and class-agnostic Faster R-CNN
  style box deltas, trained with BCE and positive-only Smooth L1.
- Trainable parameters: 99,269.

MPS verification:

- PyTorch 2.9.0 / torchvision 0.24.0 RoIAlign forward and backward succeeded
  on MPS with finite gradients.
- A four-image real train400 smoke at short side 672 completed in 14.89 s
  (3.72 s/image).
- Peak MPS driver memory: 1.64 GiB.
- Each image supplied 1,000 pre-NMS proposals; sampled positives ranged from 8
  to 14 and sampled negatives from 114 to 120.
- All 10 refiner gradient tensors were finite and nonzero on every step; the
  frozen detector had zero trainable parameters.
- Losses were finite; total loss was 1.3143 on the first image and 1.0680 on
  the fourth. This is a smoke observation, not a performance result.

Artifacts:

- `outputs/dinov3_roi_refiner/smoke_train4_seed20261014/summary.json`.
- `outputs/dinov3_roi_refiner/smoke_train4_seed20261014/roi_refiner_smoke.pt`.
- `docs/reports/dinov3_lora_fcos_roi_refiner_implementation_2026-10-14.md`.

Conclusion:

- The lightweight refiner is ready for a controlled train400 pilot.
- Its proposal recall is bounded by frozen FCOS pre-NMS proposals, and stride-16
  patch features remain a limitation for very small people.

## DINOv3 LoRA + FCOS RoI Refiner Train400 Pilot

Completed the controlled two-epoch train400 pilot with the DINOv3 ViT-S, LoRA
adapters, and FCOS proposal head frozen. Only the 99,269-parameter RoI refiner
was optimized. Evaluation used the unchanged selected val600 subset.

Training:

- Seed 20261014, short side 672, batch size 1, AdamW learning rate 3e-4.
- 1,000 pre-NMS proposals/image for matching; 128 sampled RoIs/image.
- IoU >= 0.50 positives and IoU < 0.30 negatives.
- Epoch mean loss: 0.7145 then 0.6120.
- Classification loss: 0.1416 then 0.0778.
- Box loss: 0.5728 then 0.5342.
- 800 optimizer steps, 759.0 s total runtime, 2.27 GiB peak MPS driver memory.
- Every image had positive proposals; mean 24.74 positives and 103.26 negatives
  per image.
- Frozen-detector trainable parameters remained zero.

Val600 comparison:

- Original FCOS reference was reproduced exactly: AP 0.3587, AP50 0.8139,
  AP75 0.2379, AR@100 0.4704, recall 0.8465 and R20 0.6667 at 0.4167 FP/image.
- Box refinement with original FCOS scores: AP 0.3666, AP50 0.8248, AP75
  0.2719, AR@100 0.4734, recall 0.8545 and R20 0.6724 at 0.4183 FP/image.
- Box refinement plus RoI rescoring: AP 0.3634, AP50 0.8153, AP75 0.2675,
  AR@100 0.4737, recall 0.8158 and R20 0.5690 at 0.4183 FP/image.
- Maximum IoU-0.50 recall at threshold 0.0 was unchanged at 0.9212 for box-only
  refinement. Rescoring reached 0.9306 only at 77.67 FP/image.
- At the matched 0.425 FP budget, box-only refinement recovered 14 FCOS misses
  and lost 8 FCOS detections, net +6. For visibility 20 it recovered 4 and lost
  3, net +1.
- At the same fixed FCOS threshold 0.55, box refinement recovered 8 and lost 8,
  confirming no net recall increase without the exploratory threshold change.
- RoI rescoring recovered 18 but lost 41 at the matched budget; 20 losses were
  visibility 20. The quality score suppresses heavily occluded true positives.

Conclusion:

- The box-only branch provides a measurable localization improvement (AP75
  +0.0340) but only a small recall improvement (overall +0.0080 and R20 +0.0057
  at the matched budget).
- The train400 result does not justify train5000 scaling for the primary recall
  objective. Retain box refinement as a localization option; improving proposal
  generation or feature resolution is more promising for low-visibility recall.
- All val600-selected thresholds are exploratory because val600 was used for
  operating-point selection.

Artifacts:

- `outputs/dinov3_roi_refiner/train400_seed20261014_e2_frozen_lora5k/`.
- `docs/reports/dinov3_lora_fcos_roi_refiner_train400_pilot_2026-10-14.md`.

## DINOv3 LoRA + Stride-8 FCOS Implementation

Implemented and validated an optional learned stride-8 single-level FCOS path
without changing the existing stride-16 defaults or checkpoints. No train400,
train5000, or val600 experiment was run.

Implementation:

- Added `DINOv3Stride8FCOSHead` and `Stride8FeatureAdapter` in
  `src/forestpersons/dinov3_detector.py`.
- The adapter is a depthwise 2x2 stride-2 transposed convolution followed by a
  1x1 channel mixer, initialized as exact feature replication and identity
  channel mixing.
- The new adapter has 26,400 parameters. The complete trainable configuration
  contains 73,728 LoRA, 26,400 adapter, and 524,646 reused FCOS parameters,
  totaling 624,774.
- The trained q/v LoRA weights and all compatible `proj`, `shared`,
  classification, box, and centerness FCOS tensors are reused from the best
  train5000 checkpoint. Only the three adapter tensors are new.
- FCOS target construction and decoding now accept an explicit stride, while
  retaining stride 16 as the default. Grid centers, L/T/R/B units, decoding,
  independent x/y scale inversion, clipping, and NMS were verified.
- The canonical LoRA trainer and evaluator accept `head_kind=stride8_fcos`;
  existing `fcos` and `fpn_fcos` behavior is preserved.

Assignment analysis on the deterministic train400 manifest at short side 672:

- 525 GT people across 400 images.
- Mean final positive locations increased from 7.89 at stride 16 to 8.95 at
  stride 8; stride 8 gave more positives for 148 GT.
- Visibility-20 mean positives increased from 7.19 to 8.89.
- For the 10 smallest available boxes (maximum resized side 16-32 pixels), the
  mean increased from 3.20 to 8.40.
- Stride 8 removed one overlap-related zero-positive assignment present at
  stride 16. Train400 contains no boxes with maximum resized side below 16
  pixels, so truly tiny-box coverage could not be measured empirically.

MPS smoke:

- Four real train400 images, short side 672, batch size 1, four optimizer steps.
- 5.53 s total (1.38 s/image); peak observed MPS driver memory 5.52 GiB.
- Losses were finite (0.7010-1.1498).
- Every LoRA, adapter, and reused FCOS trainable tensor received finite nonzero
  gradients on every step.
- A `stride8_fcos` checkpoint saved and reloaded through the standard loader.
- Maintained test suite: 87 passed. Repository-root collection additionally
  found two preserved standalone scripts requiring Ultralytics, which is not
  installed in `.venv-dinov3`; these were not modified.

Artifacts:

- `outputs/dinov3_lora_stride8_fcos/assignment_train400_short672/`.
- `outputs/dinov3_lora_stride8_fcos/smoke_train4_seed20261014/`.
- `docs/reports/dinov3_lora_stride8_fcos_implementation_2026-10-14.md`.

Conclusion: the implementation is ready for a controlled train400 pilot at
short side 672. Assignment density improved, but detection-metric improvement
has not yet been tested and must not be assumed.

## DINOv3 LoRA FCOS Stride-16 vs Stride-8 Train400 Comparison

Completed the controlled two-epoch comparison from the same best LoRA+FCOS
train5000 checkpoint. Both runs used train400, val600, short side 672, seed
20261014, batch size 1, gradient accumulation 4, AdamW, identical learning
rates, and unchanged focal/Smooth-L1/centerness losses. A dedicated DataLoader
RNG produced identical recorded image-order digests across both runs.

Training:

- Stride 16: losses 0.6181 then 0.6099, 4,140 positives/epoch, 200 optimizer
  steps, 910.3 s, 10.62 GiB peak observed MPS driver memory.
- Stride 8: losses 0.7311 then 0.6518, 4,697 positives/epoch, 200 optimizer
  steps, 822.1 s, 10.62 GiB peak observed MPS driver memory.
- Both runs were numerically stable with nonzero LoRA/head gradients.

Val600 COCO metrics:

- Stride 16 control: AP 0.3503, AP50 0.8116, AP75 0.2421, AR@100 0.4714.
- Stride 8: AP 0.2188, AP50 0.6693, AP75 0.0576, AR@100 0.3943.

At fixed confidence 0.60, stride 16 achieved recall 0.8211, precision 0.7555,
0.3317 FP/image, and R20 0.6207. Stride 8 achieved recall 0.7250, precision
0.5934, 0.6200 FP/image, and R20 0.5287.

On an exploratory dense threshold sweep selected on val600, both models reached
exactly 0.4167 FP/image: stride 16 at threshold 0.570 achieved recall 0.8438 and
R20 0.6724; stride 8 at threshold 0.630 achieved recall 0.6662 and R20 0.4598.
These selected thresholds are not independently validated.

Maximum IoU-0.50 recall over saved predictions down to confidence 0.001 was
0.9399 at 76.275 FP/image for stride 16 and 0.9159 at 52.177 FP/image for
stride 8. This is separate from COCO AR and has no practical FP constraint.

At the matched 0.4167 FP/image point, stride 8 recovered 22 GT missed by stride
16 but lost 155 detections, including 6 recovered and 43 lost at visibility 20.
Medium-size recall was 0.7143 versus 0.6905 at matched FP; the one COCO-small GT
was missed by both. The apparent stride-8 medium-size gain at fixed confidence
required nearly twice the FP/image and disappeared at matched FP.

Conclusion: the current stride-8 adapter does not meaningfully improve recall,
R20, AR, or localization and should not be scaled to train5000. Preserve it as
a completed negative experiment. Full details:
`docs/reports/dinov3_lora_stride8_fcos_train400_comparison_2026-10-14.md`.

## DINOv3 LoRA FCOS Hyperparameter Audit

Completed a read-only audit of the best ViT-S/16 LoRA + stride-16 FCOS
checkpoint, its frozen-head initialization, optimizer, losses, assignment,
preprocessing, and prior controlled experiments. No training or inference was
run.

Verified configuration:

- The FCOS head received 20 cached-feature epochs (100,000 updates) before two
  online LoRA+head epochs (2,500 updates); it was not trained for only two
  epochs overall.
- Online optimization used AdamW with LoRA LR 1e-4, head LR 3e-4, default
  betas `(0.9, 0.999)`, epsilon `1e-8`, weight decay 1e-4, no scheduler, no
  warmup, batch 1, gradient accumulation 4, and global gradient clipping 5.
- The best checkpoint contains model weights and history but no optimizer or
  scheduler state, so a future continuation cannot be a true optimizer resume.
- Losses are focal classification (alpha 0.75, gamma 2), log-distance Smooth L1
  (beta 0.25, weight 2), and positive-only centerness BCE (weight 1). GIoU is
  disabled.
- The head and backbone use GELU; the head has no dropout, the loaded backbone
  has no `nn.Dropout` modules and drop-path 0, and LoRA input dropout is 0.05.
- Preprocessing uses short side 672, bicubic rounding to the stride-16 grid,
  separate x/y scales, processor ImageNet normalization, no padding, and no
  data augmentation.

Important findings:

- Classification focal loss is averaged over all grid cells rather than
  normalized by positives. Train5000 has 15,955,800 grid locations and 50,600
  positives (315.3 locations per positive). At online epoch 2, classification
  contributes 0.10% of the recorded scalar objective, versus 95.35% for
  centerness. This differs from the positive-count normalization described in
  the FCOS and focal-loss papers.
- Production assignment replay found 6,431 trainer-resolved GT and 50,600
  final positive cells. Visibility-20 GT averages 7.08 positive locations,
  versus 8.26 for visibility 100. All visibility-20 GT has at least one final
  positive; one visibility-70 overlap case ends with zero.
- A confirmed lookup issue exists: the official train JSON has duplicate
  filenames, while the trainer indexes manifest rows by filename alone. This
  selects a different image ID/annotation record for 18 train5000 rows and 3
  train400 rows. Val600 has no mismatch. Existing val600 metrics remain valid,
  but future training must use image-ID-safe lookup.
- Loss decline suggests possible optimization headroom, but undertraining or
  overfitting cannot be confirmed because per-epoch validation was not saved.
  A same-LR train400 continuation did not produce a broad gain, so unchanged
  longer training is not the preferred next test.

Single recommended next experiment: after fixing manifest resolution by image
ID for both arms, run a matched two-epoch train400 A/B comparing the existing
grid-mean focal loss against focal-loss sum normalized by positive locations.
Keep alpha/gamma, model, initialization, data order, optimizer, LRs, all other
losses, and evaluation fixed. Scale to train5000 only if positive normalization
improves recall or R20 at FP/image <= 0.425 without an AR/AP collapse.

Validation: 87 maintained tests passed in 4.14 seconds with `PYTHONPATH=src`.
An initial test invocation without that source path failed at import collection;
this was an invocation issue, not a test failure in the implementation.

Full audit:
`docs/reports/dinov3_fcos_hyperparameter_audit_2026-10-14.md`.

## DINOv3 LoRA FCOS Focal-Normalization Train400 Control

Completed the controlled two-epoch comparison of grid-mean focal loss versus
focal-loss sum normalized by positive locations. Before training, manifest
resolution was corrected to use COCO `image_id` and verify `file_name`.
Corrected train400 contains 524 annotations (previous filename resolution used
525 and mismatched three rows); corrected train5000 contains 6,415 annotations
(previously 6,431 with 18 mismatched rows). Regression tests cover duplicated
filenames with distinct image IDs and filename mismatch rejection.

Both arms started from the same best train5000 LoRA+FCOS checkpoint and used
identical corrected train400 samples, order digests, seed 20261014, short side
672, AdamW parameter groups, two epochs, 200 optimizer steps, and 4,128 positive
locations per epoch. Mean training took 936.4 s and positive-count training
took 1,071.3 s. Peak observed MPS driver memory was 10.62 and 10.53 GiB.
All losses and gradients remained finite; the positive-count arm clipped 7/200
steps at the unchanged global norm 5.0, while the mean arm clipped none.

Val600 pycocotools results:

- Corrected mean continuation: AP 0.3465, AP50 0.8075, AP75 0.2247,
  AR@100 0.4685. At FP/image <= 0.425, threshold 0.570 gives recall 0.8411,
  precision 0.7135, FP/image 0.4217, and R20 0.6782.
- Positive-count continuation: AP 0.3520, AP50 0.8157, AP75 0.2327,
  AR@100 0.4697. At FP/image <= 0.425, threshold 0.560 gives recall 0.8465,
  precision 0.7172, FP/image 0.4167, and R20 0.6839.
- Original uncontinued train5000 reference: AP 0.3587, AP75 0.2379,
  AR@100 0.4704, matched-budget recall 0.8465, and R20 0.6667.

Positive-count normalization therefore improves every COCO metric and gains
four net matched GT over the corrected mean arm, including one net v20 GT,
without a higher matched FP cost. It detects 13 GT unique to that arm and loses
9 mean-arm detections. The effect is modest and does not surpass the original
reference in overall AP, AP75, or AR. A matched train5000 scale-up is cautiously
justified, but scaling only one arm would confound the loss change with the
annotation-lookup correction and additional optimization. Val600-selected
thresholds remain exploratory.

Artifacts:

- `outputs/dinov3_lora_focal_norm/train400_mean_seed20261014_from_lora5k_e2/`
- `outputs/dinov3_lora_focal_norm/train400_positive_seed20261014_from_lora5k_e2/`
- `outputs/dinov3_lora_focal_norm/train400_mean_vs_positive_seed20261014_comparison/`
- `docs/reports/dinov3_lora_fcos_focal_normalization_train400_2026-10-14.md`

Validation: 93 maintained tests passed.

## YOLO11s vs DINOv3 LoRA FCOS Paired Val600 Error Analysis

Completed a saved-prediction-only paired analysis of the fine-tuned YOLO11s
train5000 detector and the original DINOv3 ViT-S/16 + LoRA + stride-16 FCOS
train5000 detector. No inference, training, data download, or checkpoint change
was performed. Both models were evaluated on the identical val600 manifest and
749 visibility-labeled GTs with IoU-0.50 one-to-one matching. Reference
operating points were YOLO confidence 0.05 and DINO confidence 0.55.

Verified outcomes:

- Shared TP: 606; YOLO-only TP: 71; DINO-only TP: 28; shared misses: 44.
- YOLO recall 0.9039, R20 0.7701, and 0.3467 FP/image.
- DINO recall 0.8465, R20 0.6667, and 0.4167 FP/image.
- The oracle union reaches recall 0.9413 and R20 0.8448, but this uses GT to
  select detections and is not achievable fusion performance.
- Of 28 DINO-only detections, 22 are at visibility 20 or 40. Complementarity is
  real but modest; prior union/NMS and weighted-box fusion still underperformed
  YOLO at matched FP budgets.

DINOv3's 115 misses split into 59 localization misses and 56 confidence misses.
Among the 71 YOLO-only GTs, 35 are DINO localization failures and 36 have a
saved IoU>=0.50 DINO box below confidence 0.55. YOLO best candidates reach
IoU>=0.75 for 501/749 GTs versus 309/749 for DINO, confirming materially weaker
DINO localization. The largest subgroup gap is small GTs (<96-pixel maximum
side): YOLO recall 0.9000 versus DINO 0.7167.

At matched recall, DINOv3 never provides a lower tested false-alarm rate. Around
0.85 recall, YOLO requires 0.1267 FP/image versus DINO 0.4850; around 0.90,
YOLO requires 0.3467 versus DINO 5.1383. At reference points, exhaustive
unmatched prediction counts are 208 for YOLO and 250 for DINO.

Geometric unmatched-prediction categories and a stratified manual review were
saved separately. Manual crops confirm nonhuman detections for both models
(vegetation/branches for DINO; vegetation and concrete structures for YOLO),
but also reveal possible missing GT people. Therefore unmatched boxes are not
automatically labeled nonhuman. No verified person-absent local set exists;
val600 has no annotation-free images, and annotation-free train images are not
assumed person-free.

Single recommended next experiment: run a matched train5000 comparison of mean
versus positive-count focal normalization with the corrected image-ID lookup.
This targets the measured confidence/ranking deficit and follows the small but
consistent train400 gain. It is expected to be incremental and will not solve
the separate localization deficit.

Artifacts:

- `docs/reports/forestpersons_yolo11s_dinov3_lora_paired_error_analysis_2026-10-15.md`
- `scripts/analyze_yolo_dinov3_paired_errors.py`
- `outputs/error_analysis/yolo11s_vs_dinov3_lora_paired_val600_20261015/`

Validation: the analysis regenerated deterministically from saved predictions;
749 per-GT rows, 458 exhaustive unmatched-prediction rows, 32 manually reviewed
crops, and all expected plots/contact sheets were verified. The maintained test
suite passed: 93 tests in 7.89 seconds.

## DINOv3-Only and Localization Failure Analysis

Completed a saved-artifact analysis of all 28 GT people detected by DINOv3
LoRA FCOS but missed by YOLO11s, plus all 59 DINO post-NMS localization
failures. No inference, training, download, or checkpoint change was performed.
The analysis reused the val600 COCO predictions and the preserved 1,917,636-row
DINO pre-NMS candidate export with separate class and centerness probabilities.

Verified findings:

- 22/28 DINO-only GTs have visibility 20 or 40. Twenty have a valid saved YOLO
  box below confidence 0.05, five have a YOLO localization failure, and three
  have no useful saved YOLO candidate.
- DINO-only GTs are predominantly medium-size (19/28) and sitting (21/28).
  Their median area is 11,877 pixels versus 8,216 for YOLO-only GTs. No unique
  camera or weather subgroup was found.
- Of 59 DINO localization failures, 35 are scale-only by fixed geometry rules,
  23 combine center and scale error, and one is center-only. Selected boxes are
  evenly split between too large and too small (28 each), so there is no single
  directional size bias.
- The median best IoU rises from 0.438 post-NMS to 0.558 before NMS. Forty of
  the 59 failures have a raw IoU>=0.50 candidate. Of those 40, 24 are removed
  by confirmed NMS competition and 16 fall below top-300 ranking.
- The best-localized raw boxes have much lower median combined/class/centerness
  scores (0.207/0.102/0.326) than the selected post-NMS boxes
  (0.468/0.368/0.572), confirming score/localization misalignment.
- Across all 749 GTs, YOLO best saved candidates reach IoU>=0.75 for 66.9%
  versus 41.3% for DINO. At visibility 20 the rates are 47.1% versus 25.3%.
  DINO localization is weaker at every size, not only for small people.

Single recommended next experiment: add a lightweight FCOS IoU-quality scalar
used only for top-k/NMS ordering, while retaining the original FCOS confidence
for final filtering. Test first on train400 and judge it by AP75, AR@100, and
recall/R20 at FP/image <=0.425. This directly targets the 40 valid raw boxes
without repeating failed GIoU, FPN, stride-8, or global rescoring changes.

Artifacts:

- `docs/reports/dinov3_only_localization_failure_analysis_2026-10-15.md`
- `scripts/analyze_dinov3_only_localization_failures.py`
- `outputs/error_analysis/dinov3_only_localization_val600_20261015/`

Validation: 93 maintained tests passed in 4.01 seconds with
`PYTHONPATH=src .venv-dinov3/bin/python -m pytest -q tests`. An unscoped root
`pytest` invocation additionally collected `test_dinov3.py` and `test_yolo.py`
and stopped because `.venv-dinov3` intentionally lacks Ultralytics; this did
not affect the maintained `tests/` suite.

## DINOv3 FCOS Ranking Oracle and Candidate Recovery

Completed an analysis-only ranking oracle study from the preserved val600
pre-NMS FCOS candidate dump. No inference, training, dataset download, or
checkpoint change was performed.

Canonical post-processing was reproduced exactly: the 0.001 combined-score
floor, top 300 before NMS, and NMS IoU 0.50 produced the same 46,586 boxes as
the saved canonical output. Maximum box error was 0.0 pixels and maximum score
error was 4.82e-8.

Verified findings:

- Classification-only top-k raises maximum recall from 0.9212 to 0.9306 and
  AR@100 from 0.4704 to 0.4730, but gives no recall or R20 gain at
  FP/image <=0.425. Classification-only NMS ordering and centerness-based
  variants reduce matched-budget recall.
- Strict IoU-oracle top-k retains all 40 known valid raw candidates, but current
  NMS keeps only 5. Strict IoU-oracle NMS within the current top-300 recovers a
  final IoU>=0.50 candidate for 32/40. Combined oracle top-k and NMS recovers
  all 40 at the candidate floor.
- With original final confidence, the combined oracle detects only 4/40 at the
  target FP budget. Ranking alone is therefore insufficient.
- Combined oracle ordering raises maximum recall to 0.9746, maximum R20 to
  0.9310, and AR@100 to 0.6415, but AP falls because the recovered boxes retain
  low original confidence.
- A strict, GT-informed one-candidate-per-GT ceiling reaches AP 0.6436, AP75
  0.7228, AR@100 0.6441, recall 0.9746, and R20 0.9310. This is explicitly a
  non-deployable geometry ceiling, not a detector result.

Decision: proceed with a controlled train400 FCOS IoU-quality-head pilot, but
reject a rank-only design. Predicted quality must participate in top-k, NMS,
and final confidence calibration, with mixing selected on training-only data.
Judge success by AP/AR and recall/R20 at FP/image <=0.425; retaining more boxes
alone is insufficient.

Artifacts:

- `docs/reports/dinov3_fcos_ranking_oracle_2026-10-15.md`
- `scripts/analyze_fcos_ranking_oracle.py`
- `outputs/error_analysis/dinov3_fcos_ranking_oracle_val600_20261015/`

Validation: ranking-oracle artifact assertions passed and all 93 maintained
tests passed in 5.05 seconds.

## DINOv3 LoRA FCOS IoU-Quality Head Train400 Control

Completed a matched two-epoch train400 continuation testing an optional
161-parameter positive-only IoU-quality branch. Both arms started from the same
original train5000 LoRA+FCOS checkpoint, used corrected image-ID lookup,
positive-count focal normalization, seed 20261015, identical sample order,
200 optimizer steps, and unchanged stride-16/top-300/NMS settings. Control
training took 1,188.7 s with 10.53 GiB peak observed MPS driver memory; quality
training took 1,142.8 s with 10.62 GiB. Losses and gradients remained finite.

Quality-score powers and thresholds were selected on a deterministic 100-image
holdout from train5000 excluding train400. Calibration selected the original
score (`quality_power=0`); the best nonzero ablation was power 0.25. On val600,
the matched control obtained AP 0.3510, AP75 0.2260, AR@100 0.4692, recall
0.8478 and R20 0.6897 at 0.4117 FP/image. The quality model with its original
score obtained AP 0.3526, AP75 0.2312, AR@100 0.4677, recall 0.8478 and R20
0.6839 at the same FP rate. Quality-aware scoring obtained AP 0.3485, AP75
0.2234, AR@100 0.4682, recall 0.8451 and R20 0.6782 at 0.4217 FP/image.

Predicted quality correlates moderately with actual candidate IoU (Pearson
0.496 and Spearman 0.499 on 98,923 overlapping raw candidates), but does not
improve the known failure set. For the prior 40 cases, both legacy and
quality-aware scoring retain 33 through top-300, 15 after NMS, and six at their
matched-budget thresholds. Quality-aware scoring recovers one overall GT and
loses three versus control. Calibration-locked thresholds also exceed the
val600 FP budget, indicating score-distribution shift.

Decision: do not scale this multiplicative IoU-quality formulation to
train5000. It learns a real signal but does not improve top-k/NMS recovery,
confidence calibration, AP/AR, recall, or R20 at the operational FP budget.

Artifacts:

- `docs/reports/dinov3_lora_fcos_iou_quality_train400_2026-10-15.md`
- `outputs/dinov3_lora_fcos_quality/`
- `scripts/prepare_fcos_quality_calibration.py`
- `scripts/analyze_fcos_quality_head.py`
- `scripts/summarize_fcos_quality_experiment.py`

## Official DEIMv2-S Zero-Shot ForestPersons Pilot

Evaluated the official `Intellindust/DEIMv2_DINOv3_S_COCO` checkpoint locally
on Apple M4 MPS without training or checkpoint conversion. The exact official
`PyTorchModelHubMixin` wrapper and repository commit `1d2ca421` were used in a
separate `.venv-deimv2` environment. Direct Transformers `AutoConfig` loading
does not support this exact custom model repository, even though recent
Transformers releases contain the DEIMv2 architecture.

The official S model has 9,779,838 parameters and uses a 192-dimensional
ViT-Tiny distilled from DINOv3-S, Spatial Tuning Adapter features at strides
8/16/32, and a four-layer 300-query decoder. It is not the same DINOv3 ViT-S
backbone used by our custom detector. The 39.4 MB official weights and config
were pinned and hashed. Research evaluation is permitted; commercial use is
not permitted without a separate license.

MPS inference succeeded on smoke4, val32, and all val600 images. Val600 used
749 GT persons and produced 14,381 saved person-class query predictions. Local
COCO metrics matched pycocotools exactly:

- AP 0.3408, AP50 0.5693, AP75 0.3544, AR@100 0.6016.
- At the exploratory val600-selected confidence 0.175: recall 0.5033,
  precision 0.6294, FP/image 0.3700, R20 0.1782, R40 0.4059, R70 0.5907,
  and R100 0.7689.
- Maximum saved-query recall at score 0 was 0.9146 but required 22.83
  FP/image; this is threshold-specific recall, not COCO AR.
- Steady MPS latency was 0.0790 s/image, val600 inference took 47.63 s, and
  observed peak MPS driver allocation was 1.16 GiB. CPU fallback was not used.

Conclusion: zero-shot DEIMv2-S is not competitive with the ForestPersons-
trained YOLO11s or DINOv3 LoRA FCOS models at the operational FP budget,
especially at 20% visibility. It nevertheless offers a stronger localization
foundation than the custom FCOS head: AR@100 is 0.6016 and AP75/AP50 is 0.623,
versus 0.4704 and 0.292 for LoRA FCOS. A controlled train400 DEIMv2-S
fine-tuning feasibility pilot is justified; a DEIMv2-L val32 smoke is also
scientifically useful because L uses DINOv3 ViT-S.

Artifacts:

- `docs/reports/deimv2_s_zero_shot_forestpersons_2026-10-15.md`
- `outputs/deimv2_zero_shot/`
- `scripts/evaluate_deimv2_forestpersons.py`
- `src/forestpersons/deimv2_adapter.py`

## DEIMv2-S Fine-Tuning Feasibility on Apple M4

Completed a one-class DEIMv2-S training feasibility audit and two-image
gradient smoke. No multi-epoch training, new checkpoint download, or baseline
modification was performed.

Verified findings:

- The official trainer is CUDA-oriented, but the active detector and losses do
  not require a compiled CUDA extension. The active deformable attention uses
  PyTorch `grid_sample`.
- PyTorch 2.9 MPS cannot run native `grid_sampler_2d_backward`. Training works
  with the documented `PYTORCH_ENABLE_MPS_FALLBACK=1` CPU fallback.
- The official distribution integral's valid one-dimensional `F.linear`
  triggers an MPSGraph shape assertion during training. An algebraically
  identical MPS weighted-sum implementation was added and verified against
  official CPU values and gradients; upstream source was not modified.
- ForestPersons category ID 1 is mapped to internal label 0. The pretrained
  COCO person row initializes all one-class score heads and the denoising
  class embedding. All other compatible weights are retained.
- Existing data remain valid by image ID: train400 has 400 readable images and
  524 raw annotations; the one-class train5000 export has 5,000 images and
  6,415 annotations; val600 has 600 images and 749 valid annotations.
- Frozen-transformer smoke: 4,202,225 trainable parameters, total loss
  30.1222, all finite gradients, 1.59 s step, 1.34 GiB peak observed MPS
  driver memory.
- Full-model smoke: 9,688,433 trainable parameters, total loss 24.6675, all
  finite gradients, 0.88 s step, 2.45 GiB peak observed MPS driver memory.
  One optimizer step changed 479 trainable parameter tensors.
- Full-model train400 fine-tuning is memory-feasible at batch 1 in float32.
  A two-epoch pilot is estimated at roughly 15-35 minutes including normal
  overhead, but this estimate requires a 20-image timing check.
- DEIMv2-L zero-shot is likely locally feasible: it uses the actual DINOv3
  ViT-S/16 backbone, has 32.2M parameters and 96.7 GFLOPs, and does not need
  backward. No L weights were downloaded or executed.
- The DEIMv2 License is non-commercial. LogXY needs explicit commercial
  authorization before product integration or deployment; third-party license
  terms remain applicable.

Decision: a controlled train400 pilot is technically justified, using full
one-class fine-tuning, batch 1, accumulation 4, float32, official losses/LRs,
and explicit MPS CPU fallback. This audit proves gradient execution only, not
convergence or detection improvement.

Artifacts:

- `docs/reports/deimv2_s_mps_finetuning_feasibility_2026-10-15.md`
- `scripts/smoke_deimv2_finetune_mps.py`
- `outputs/deimv2_local/finetune_smoke/`
- `src/forestpersons/deimv2_adapter.py`

Validation: 105 maintained tests passed in 3.83 seconds. The smoke script and
adapter passed Python compilation, and the saved MPS smoke JSON validated.

## DEIMv2-S Train400 Full-Model Pilot Readiness

Prepared, but did not start, the controlled two-epoch DEIMv2-S train400 pilot.
The full command is gated by explicit non-commercial-research and supervisor
confirmation flags because the DEIMv2 license prohibits commercial use.

Implemented:

- `scripts/train_deimv2_forestpersons.py`: guarded full-model MPS trainer with
  batch 1, accumulation 4, float32, exact official one-class losses, four
  official optimizer parameter groups, finite checks, atomic resumable
  checkpoints, JSONL logs, loss history, and memory/timing monitoring.
- `src/forestpersons/deimv2_training.py`: image-ID-safe manifest resolution,
  clipped xywh-to-normalized-cxcywh conversion, official criterion/optimizer
  groups, pilot-scaled upstream flat-cosine scheduler, RNG state, and atomic
  checkpoint utilities.
- Fine-tuned one-class checkpoint loading in the existing DEIMv2 adapter and
  evaluation runner. Zero-shot behavior remains unchanged.
- Train-derived calibration locking through
  `scripts/select_deimv2_calibration_threshold.py`; it rejects val summaries.
- Machine-readable configuration at
  `experiments/deimv2_local/configs/forestpersons_train400_fullmodel_seed20261015.json`.

Verified data and initialization:

- train400: 400 images and 524 corrected annotations, resolved by image ID.
- calibration100: 100 train images with zero filename overlap with train400;
  calibration is excluded from gradient updates.
- All ForestPersons categories map to internal person label 0. Eleven
  class-dependent tensors are initialized from the COCO person row.
- Actual optimizer groups use LR 2.5e-5 for DINOv3-distilled backbone decay
  and no-decay parameters, LR 5e-4 for detector decay/no-decay parameters, and
  zero weight decay for normalization/BN/bias parameters.

Completed only a bounded 20-image/five-update technical timing validation:

- Mean loss 34.3155; all losses and gradients remained finite.
- One expected `grid_sampler_2d_backward` CPU-fallback warning; no OOM.
- Warm steady-state accumulated-step median 1.906 s.
- Peak observed MPS driver memory 2.583 GiB.
- Projected 200-step model loop 6.35 minutes; practical two-epoch estimate
  8-12 minutes plus calibration and val600 evaluation.
- Fine-tuned checkpoint reload and two-image evaluation smoke passed. Its
  two-image metrics are not research results.
- Resumable checkpoint size is approximately 112 MiB; planned outputs need
  roughly 450 MiB.

Full train400 status: **not started**. Exact post-approval training and
evaluation commands are recorded in
`docs/reports/deimv2_s_train400_readiness_2026-10-15.md`.

Artifacts:

- `docs/reports/deimv2_s_train400_readiness_2026-10-15.md`
- `outputs/deimv2_finetune/readiness_benchmark20_seed20261015/`
- `outputs/deimv2_finetune_readiness_benchmark20_seed20261015.log`

Validation: 111 maintained tests passed in 4.00 seconds. Syntax/configuration
checks, checkpoint reload, evaluation smoke, and the full-run supervisor gate
passed. No full train400 output directory was created.

## YOLO11s + DINOv3 FCOS Selective Fusion

Completed a prediction-level selective-fusion study using the existing
train5000 YOLO11s and DINOv3 ViT-S LoRA FCOS checkpoints. No detector training,
checkpoint modification, or dataset download was performed.

- Verified val600 saved prediction floors: YOLO 0.0010 with 1,737 boxes below
  0.05; DINOv3 actual minimum 0.0957. Existing val600 inference was reused.
- Reproduced the canonical fixed points exactly: YOLO conf 0.05 recall 0.9039,
  precision 0.7650, 0.3467 FP/image; DINO conf 0.55 recall 0.8465, precision
  0.7172, 0.4167 FP/image.
- Created calibration200 from the official validation split outside val600:
  200 local images, 50 targeted per visibility, 252 GT, zero val600 overlap.
- Calibration selected selective addition gates (YOLO >= 0.075, DINO >= 0.55,
  duplicate IoU 0.30) and supported YOLO rescue gates (YOLO keep >= 0.10,
  rescue >= 0.01, DINO support >= 0.50, support IoU >= 0.30).
- Calibration-locked fusion transferred with higher recall but exceeded the
  target FP budget on val600: method A recall 0.9226/R20 0.8161 at 0.4633
  FP/image; method B recall 0.9212/R20 0.7989 at 0.4383 FP/image.
- Exploratory val600 matched-budget method B reached recall 0.9212 and R20
  0.7989 at exactly 0.425 FP/image versus YOLO recall 0.9119 and R20 0.7759 at
  0.4100 FP/image. It gained ten GT, lost three and added nine FP relative to
  matched-budget YOLO. These thresholds are val600-selected and not unbiased.
- Selective A/B reduced AP and AR@100 relative to YOLO. Calibrated support
  ranking raised AR@100 to 0.6409 but reduced operational recall.
- Decision: promising exploratory complementarity, but no confirmed operational
  fusion win. Freeze parameters and confirm once on an independent held-out
  validation subset before any complex fusion training.

Artifacts:

- `docs/reports/forestpersons_yolo_dinov3_selective_fusion_2026-10-15.md`
- `src/forestpersons/selective_fusion.py`
- `scripts/create_fusion_calibration_subset.py`
- `scripts/evaluate_selective_fusion.py`
- `tests/test_selective_fusion.py`
- `outputs/fusion/yolo_dino_selective_20261015/selective_eval_verified/`

Validation: 116 maintained tests passed in 3.92 seconds. Python compilation,
JSON/CSV integrity checks, canonical metric reproduction and plot rendering all
passed. Bare repository-wide pytest discovery additionally collects vendored
DEIMv2 tests and legacy root smoke scripts; it stops on missing optional
`tensorboard`/`ultralytics` dependencies before reaching the maintained suite.

## Independent YOLO11s + DINOv3 Selective-Fusion Holdout

Completed a frozen, independent evaluation on 1,200 additional official
ForestPersons validation images. No training, checkpoint changes, calibration
refit, threshold adjustment, or fusion-parameter tuning was performed.

- Holdout: 1,200 readable images and 1,461 GT; 300 target images per visibility;
  zero filename/image-ID/SHA-256 overlap with val600, fusion calibration200,
  train400, train5000, calibration100 and earlier smoke manifests.
- Limitation: all 50 selected sequence folders also occur in protected
  manifests, so the holdout is exact-image-disjoint but not scene-disjoint.
- Frozen YOLO at conf 0.04: recall 0.9062, R20 0.7859, precision 0.7662,
  0.3367 FP/image, AR@100 0.6373 (1,324 TP / 404 FP / 137 FN).
- Frozen Selective A: recall 0.9172, R20 0.8035, precision 0.7334,
  0.4058 FP/image, AR@100 0.6238. It rescued 24, lost 8, netted +16 GT and
  added 83 FP versus YOLO.
- Frozen Selective B: recall 0.9185, R20 0.8035, precision 0.7599,
  0.3533 FP/image, AR@100 0.6260. It rescued 23, lost 5, netted +18 GT and
  added 20 FP versus YOLO.
- Both fusion methods satisfy the strict 0.425 FP/image limit without holdout
  tuning. Paired 10,000-replicate bootstrap overall recall differences exclude
  zero: A [+0.0035,+0.0184], B [+0.0049,+0.0202]. R20 differences are positive
  but their intervals include zero.
- AP/AR remain lower than YOLO, so fusion is a recall-oriented operating mode.
  Keep Selective B; deprioritize A and do not start complex fusion training.

Artifacts:

- `docs/reports/forestpersons_yolo_dinov3_selective_fusion_independent1200_2026-10-15.md`
- `outputs/fusion/yolo_dino_selective_independent1200_20261015/`
- `outputs/subsets/forestpersons_val_fusion_independent_1200_seed20261015_manifest.json`
- `experiments/fusion/configs/yolo_dino_selective_frozen_20261015.json`
- `scripts/create_fusion_independent_holdout.py`
- `scripts/evaluate_selective_fusion_holdout.py`

Validation: 118 maintained tests passed in 4.97 seconds. The two new paired
bootstrap tests passed; both holdout scripts compiled; manifest, frozen-config,
summary, comparison CSV and experiment-registry structure checks passed.

## Weitefeld Cross-Dataset Pilot200

Completed a local, zero-shot transfer pilot using the frozen ForestPersons
YOLO11s, DINOv3 ViT-S LoRA + FCOS, and Selective Fusion B systems. No model was
trained or retuned, and no bulk strip archive was downloaded.

- Audited all 34,424 official metadata rows. After exact deduplication there
  are 33,367 labels, including 1,741 class-3 candidate labels (1,740 valid) in
  1,416 images. The paper's 405 physical findings span all classes; `data.txt`
  does not expose a finding ID, so exact unique class-3 identities are unknown.
- Verified category IDs and the official lower-left box conversion against the
  web viewer and released benchmark notebook: `(x, y-height, x+width, y)`.
- Built deterministic seed-20261015 pilot200: 127 class-3 track-view images,
  73 unannotated-context images (explicitly unknown, not negative), 155 valid
  class-3 boxes, all 15 strips, and 48 provisional strip-track proxies.
- Selectively downloaded and verified 200/200 official 8416x6032 JPEGs through
  direct URLs supplied by the official strip indexes. Transfer: 2.615 GiB in
  567.6 seconds. No 144.1 GB strip archive was downloaded.
- Ran full-image and equal-coverage 2048/256 tiled inference. YOLO full/tiled
  latency was 0.407/1.909 s per image; DINO was 0.769/4.134 s per image.
- At frozen ForestPersons operating points, all systems localized 0/155
  class-3 boxes at IoU 0.50; AP/AR are zero. This was not a coordinate bug:
  low-score tiled candidates maxed at IoU 0.254 (YOLO) and 0.451 (DINO).
- Median class-3 size is 41x37 source pixels. Full-image resizing reduces this
  to roughly 3-5 model-input pixels. Tiling improves overlap but predicted
  boxes remain much larger than official tiny boxes.
- Unmatched outputs per image are nondefinitive because labels are incomplete,
  and class 3 includes suspected people later described by police as non-person
  objects or no abnormality. The result is a class-3 localization diagnostic,
  not clean person precision/recall.
- Decision: do not automatically download the remaining 800 images. First
  obtain/adjudicate explicit person views and predeclare a tiny-target metric
  such as center-in-box alongside IoU, preferably with physical finding IDs.

Artifacts:

- `docs/reports/weitefeld_cross_dataset_pilot200_2026-10-15.md`
- `outputs/weitefeld/pilot200_manifest.json`
- `outputs/weitefeld/pilot200_predictions/`
- `outputs/weitefeld/pilot200_evaluation/`
- `outputs/weitefeld/pilot200_analysis/`
- `data/weitefeld/images/pilot200/download_verification.json`
- `src/forestpersons/weitefeld.py`
- `scripts/prepare_weitefeld_pilot.py`
- `scripts/download_weitefeld_pilot.py`
- `scripts/predict_weitefeld_pilot.py`
- `scripts/evaluate_weitefeld_pilot.py`
- `scripts/analyze_weitefeld_pilot.py`

Validation: 126 maintained tests passed in 5.43 seconds. All six Weitefeld
scripts/modules compiled; deterministic manifest regeneration was byte-for-byte
identical; 200/200 images reopened successfully at 8416x6032 with zero missing
or corrupt files; registry CSV structure remained valid.

## Weitefeld Annotation Verification and Tiny-Object Localization

Completed an analysis-only audit of all 155 class-3 boxes in the existing
pilot200. No images were downloaded, no inference was rerun, and no model,
checkpoint, fusion rule, or threshold was changed.

- Generated a reviewer-ready CSV, local HTML gallery, 155 individual
  full/context/target panels, and 39 contact-sheet pages. No annotation was
  automatically marked confirmed person.
- Police-comment evidence: 0 confirmed persons; 134 provisional non-person
  boxes; 18 uncertain person/cyclist descriptions explicitly marked not
  checked; and 3 uncertain rows with no police comment.
- Found annotation multiplicity: 25 images contain multiple class-3 boxes;
  11/31 within-image annotation pairs overlap at IoU >=0.50. Missing physical
  finding IDs prevent resolving whether these are distinct targets.
- Full-image preprocessing reduces the median 41x37 annotation to 3.12x2.81
  YOLO pixels or 4.57x4.12 DINO pixels. Existing tiling raises these to
  12.81x11.56 and 13.45x12.14 pixels.
- Frozen operating points remain zero at IoU 0.50. Tiled diagnostic recall is
  3/155 YOLO at IoU 0.10 and 1/155 DINO at IoU 0.10/0.25; fusion is zero.
- At the non-deployable saved-candidate floor 0.001, tiled YOLO has 10/155 GT
  with best IoU >=0.10 and 2/155 >=0.25; DINO has 24/155 and 7/155. Neither has
  an IoU >=0.50 candidate.
- DINO shows better regional localization: median tiled selected-candidate
  center error 104 pixels versus YOLO 424 pixels. However, DINO's median
  overlapping candidate is 44.4x the annotation area, and 125/155 cases are
  categorized as overlap with severe scale mismatch. YOLO's dominant failure
  is no nearby candidate (113/155).
- DINO's advantage is absent for the 58 COCO-small source boxes (0/58 at IoU
  >=0.10) and concentrated in medium/large boxes. It is therefore not evidence
  that DINO solves Weitefeld's smallest person candidates.
- Decision: Weitefeld is not suitable for confirmed-person recall in its
  current form. Manually review the 21 uncertain boxes before any bounded
  finer-tiling diagnostic. Use an exhaustively labeled person dataset such as
  HERIDAL or SARD for the next quantitative cross-dataset benchmark, subject to
  a separate license/split audit. Do not download the remaining 800 images.

Artifacts:

- `docs/reports/weitefeld_annotation_verification_tiny_localization_2026-10-16.md`
- `scripts/review_weitefeld_annotations.py`
- `tests/test_weitefeld_review.py`
- `outputs/weitefeld/annotation_review_verified_20261016/`

Validation: 129 maintained tests passed in 5.53 seconds. The analysis script
compiled; all 155 CSV rows, 155 individual panels, 39 contact sheets, summary
JSON, plots, overlap-pair table, and HTML index were generated; registry CSV
structure and review-status vocabulary were checked.

## SARD Above-Canopy RGB Cross-Dataset Pilot

Completed a local, frozen-model benchmark on the complete 200-frame SARD v1.0
mountain scenario. HERIDAL was audited first but not used because its original
host refused connections and current official files, split counts, and license
could not be verified. No model was trained or retuned.

- Sparse-checked out the official SARD v1.0 mountain directory at commit
  `8961f735580b9127e24f1a8bad3ad8bbbe1a3d03`: 200 3840x2160 images, 200 label
  files, 305 valid person boxes, 101 positive frames, and 99 empty-label frames.
- Verified every image/label pair and visualized sample boxes. The release
  files differ by one frame from the README's stated 100 positive/100 negative
  mountain split.
- The source is sequence-correlated: dHash identifies seven clip segments and
  median adjacent-frame distance is 7/256 bits. Results are not 200 independent
  scenes.
- At the frozen operating points, YOLO11s achieved recall 0.0787, AP 0.0052,
  AR@100 0.0482, and apparent 8.575 FP/image. DINOv3 LoRA FCOS achieved recall
  0.1311, AP 0.0160, AR@100 0.1000, and apparent 0.800 FP/image. Frozen Fusion B
  achieved recall 0.0721, AP 0.0048, AR@100 0.0249, and apparent 5.750 FP/image.
- Complementarity: both 17, YOLO-only 7, DINO-only 23, both-miss 258. Fusion B
  rescued 1 YOLO miss but lost 3 YOLO true detections.
- All 207 COCO-medium source boxes were missed at fixed thresholds. Median
  people shrink to 9.17x18.0 pixels at YOLO input and 17.11x33.6 at DINO input.
- A separate post-hoc 30-frame tiling diagnostic on the 150-person hardest
  clip recovered only 3 YOLO and 0 DINO detections, while raising apparent
  FP/image to 44.1 and 2.8 respectively. Do not mix this with the primary result.
- SARD Zenodo is open access but specifies only `other-open`; no concrete
  license text exists in the repository. Treat the data as research-only until
  redistribution and company-use rights are clarified.

Artifacts:

- `docs/reports/sard_above_canopy_rgb_cross_dataset_pilot_2026-10-16.md`
- `src/forestpersons/sard.py`
- `scripts/prepare_sard_pilot.py`
- `scripts/predict_sard_pilot.py`
- `scripts/evaluate_sard_pilot.py`
- `scripts/analyze_sard_pilot.py`
- `tests/test_sard.py`
- `outputs/sard/`

Decision: do not tune fusion or detectors on the seven correlated SARD clips.
The next defensible above-canopy benchmark is the official HERIDAL held-out
split, after official access and licensing are resolved.

Validation: 135 maintained tests passed in 5.60 seconds. All five new SARD
modules/scripts compiled; 200/200 images and labels were verified; prediction
outputs cover all 200 image IDs; pycocotools evaluation completed for all three
methods; primary and tiled galleries, comparison CSVs, per-GT diagnostics,
segment tables, and recall-FP curves were saved.

## 2026-10-16 — DINOv3 Multi-View Feature Fusion Feasibility and Pilot

Cancelled the unfinished custom DINOv3 DETR-head experiment before training.
The project directory is not a Git repository, so cleanup was verified by
filesystem inspection rather than Git status/diff. Removed only the three new
unfinished DETR files: `src/forestpersons/dinov3_detr.py`,
`scripts/train_dinov3_lora_detr.py`, and
`scripts/evaluate_dinov3_lora_detr.py`. No DETR checkpoint/result/process
existed; historical MMDetection preparation and all validated experiments were
preserved.

Dataset audit:

- Weitefeld flight strips have no local camera calibration and class 3 is not
  confirmed-person GT (0 confirmed, 134 explicit negative, 21 uncertain), so
  they cannot support person-recall multi-view evaluation.
- SARD mountain frames are sequence-correlated and annotated, but lack local
  camera poses/calibration.
- ForestPersons contains adjacent frames in 262 train and 57 validation
  sequence folders with confirmed per-frame person boxes, but no official
  camera poses, homographies, or track IDs.
- The official person-search AOS release has 18 flights, KML flight metadata,
  and rectification code. Its smallest relevant packages are approximately
  4.5 GB low-resolution RGB and 8.0 GB prepared YOLO data, so no download was
  made without approval.

Implemented an exploratory inference-only pilot using the existing DINOv3
ViT-S rank-4 q/v LoRA + stride-16 FCOS train5000 checkpoint. Eight unique
ForestPersons validation sequences supplied eight three-view groups (24 views,
3 visibility-20 and 5 visibility-40 reference people). ORB/RANSAC image
homographies were retained only with strong image registration and projected
source/reference GT IoU >=0.50. GT therefore qualifies correspondence and makes
the sample selection-biased; it is not used in homography estimation or model
inference.

The shared encoder extracts each view at short side 672. Source patch features
are warped to reference patch centers, averaged only where valid, L2-normalized,
and passed through the unchanged FCOS head. At fixed confidence 0.55 and NMS
IoU 0.50:

- Single reference: 7 TP, 3 FP, 1 FN; recall 0.875; precision 0.700;
  FP/image 0.375; AP 0.3703; AP50 0.8500; AP75 0.2145; AR@100 0.4375.
- Aligned three-view fusion: 8 TP, 0 FP, 0 FN; recall/precision 1.000;
  FP/image 0; AP 0.4215; AP50 1.0000; AP75 0.2145; AR@100 0.5000.
- Group 08 (visibility 40) was rescued, with best candidate IoU increasing
  from 0.5525 to 0.7464; no fixed-threshold detections were lost.
- Runtime was 0.471 s/group single-view and 1.524 s/group end-to-end
  three-view; peak MPS driver allocation was about 1.63 GiB.

These eight selected cases prove technical feasibility, not general benefit.
AP75 did not improve and best-candidate IoU worsened in three groups. The next
step is an approved official AOS data/metadata audit and a larger
geometry-grounded inference-only benchmark before any fusion training.

Artifacts:

- `src/forestpersons/multiview.py`
- `scripts/prepare_forestpersons_multiview_pilot.py`
- `scripts/evaluate_dinov3_multiview_pilot.py`
- `tests/test_multiview.py`
- `docs/reports/dinov3_multiview_feature_fusion_pilot_2026-10-16.md`
- `outputs/multiview/forestpersons_val_pilot8_seed20261016/`

Validation: 140 maintained tests passed in 3.96 seconds, including five new
multi-view geometry/fusion tests. New scripts compiled successfully and the
48-row experiment registry parsed with the expected nine columns. An
unrestricted repository-root pytest command additionally collected vendored
DEIMv2 tests and legacy root smoke scripts, which require optional
`tensorboard`/`ultralytics` packages not installed in `.venv-dinov3`; the
maintained `tests/` suite is unaffected.

## 2026-10-17 — ForestPersons Multi-View Feature Fusion Benchmark49

Scaled the inference-only DINOv3 multi-view study without training, checkpoint
changes, downloads, or threshold tuning. A new selector used only validation
sequence/frame metadata and image-only ORB/RANSAC registration; annotations,
visibility and detector outputs were excluded from group selection.

Selection and integrity:

- Requested 50 groups; 49 three-view groups passed unchanged thresholds,
  yielding 147 unique images from 49 unique sequences.
- One earlier and one later source frame were required for each reference.
- Logged 640 rejected reference attempts and 4,690 source registration
  attempts with explicit rejection reasons.
- Zero train/validation filename or sequence overlap and zero exact-image
  overlap with the prior pilot8. Six sequence names overlap the pilot8 scenes.
- The frozen references contain 85 unique official annotations: visibility
  counts 20/40/70/100 = 12/15/22/36. Twenty-three reference frames contain
  multiple people. One-to-one reference-view matching prevents duplicate GT
  credit.

Frozen evaluation used the existing DINOv3 ViT-S q/v LoRA + stride-16 FCOS
train5000 checkpoint, short side 672, confidence 0.55, and NMS/match IoU 0.50.
Equal valid-region feature averaging was applied before the unchanged FCOS
head.

| Metric | Single view | Multi-view mean |
|---|---:|---:|
| TP / FP / FN | 74 / 12 / 11 | 50 / 21 / 35 |
| Recall | 0.8706 | 0.5882 |
| R20 / R40 / R70 / R100 | 0.6667 / 0.8000 / 0.9091 / 0.9444 | 0.6667 / 0.6000 / 0.5909 / 0.5556 |
| FP/image | 0.2449 | 0.4286 |
| AP / AP50 / AP75 | 0.4142 / 0.8778 / 0.3099 | 0.2291 / 0.6124 / 0.0628 |
| AR@100 | 0.5094 | 0.3600 |

Fusion rescued 2 annotations and lost 26, net -24. The sequence-cluster paired
bootstrap recall difference is -0.2824 with 95% interval
[-0.4142, -0.1591]. R20 is unchanged but based on only 12 people.

Post-selection correspondence analysis found that global image registration
does not reliably align people: 23/85 GT align at IoU>=0.50 in both source
views, 51/85 in at least one, and 34/85 in neither. In the neither-source group,
single recall is 0.882 versus fused recall 0.235, accounting for a net loss of
22 detections. Moving people, pose changes, depth parallax and dynamic
occlusion remain after static forest background alignment. Naive equal feature
averaging should not be trained or scaled.

Runtime was 0.461 s/group for single-reference inference and 1.513 s/group for
the complete three-view pipeline; peak MPS driver allocation was about 2.26
GiB.

Recommended next step: with approval, audit official AOS
`RAW_lowresRGB.zip` (4,516,263,778 bytes) for KML poses/rectification and
`YOLO.zip` (7,955,819,284 bytes) for labels and split mapping. Verify raw-frame,
camera-pose, rectified-image and annotation identity before implementing a
target-depth-aware or correspondence-aware fusion method. No AOS data were
downloaded.

Artifacts:

- `docs/reports/dinov3_multiview_feature_fusion_benchmark49_2026-10-17.md`
- `scripts/prepare_forestpersons_multiview_benchmark.py`
- `scripts/evaluate_dinov3_multiview_benchmark.py`
- `scripts/analyze_forestpersons_multiview_correspondence.py`
- `scripts/summarize_forestpersons_multiview_benchmark.py`
- `tests/test_multiview_benchmark.py`
- `outputs/multiview/forestpersons_val_benchmark50_seed20261016/preparation/`
- `outputs/multiview/forestpersons_val_benchmark49_seed20261016/`

Validation: 143 maintained tests passed in 4.65 seconds. All new scripts
compiled in their intended environments; the 49-row experiment registry
parsed correctly; artifact checks confirmed 49 groups, 147 unique views, 85
per-GT rows, 12 visual examples, 2 rescues and 26 losses.

## 2026-10-17 — Alignment-Aware Selective DINOv3 Multi-View Fusion

Completed a no-training A/B/C experiment on the existing ForestPersons
benchmark49 development set. The new non-trainable gate preserves reference
features, requires pointwise and local 3x3 DINOv3 cosine agreement plus valid
homography support, caps combined source weight at 0.50, and falls back exactly
to the reference where no source is reliable. No annotations or detections are
used by the gate.

Frozen A/B COCO dumps reproduced saved recall, FP/image, AP and AR@100 exactly
before selective inference. At fixed confidence 0.55:

| Metric | Single | Equal mean | Selective |
|---|---:|---:|---:|
| Recall | 0.8706 | 0.5882 | 0.8824 |
| R20 / R40 / R70 / R100 | .6667/.8000/.9091/.9444 | .6667/.6000/.5909/.5556 | .6667/.8000/.9091/.9722 |
| Precision / FP-image | .8605 / .2449 | .7042 / .4286 | .8721 / .2245 |
| AP / AP50 / AP75 | .4142/.8778/.3099 | .2291/.6124/.0628 | .4183/.8971/.2758 |
| AR@100 | .5094 | .3600 | .5235 |

Selective fusion restored all 26 single-view detections lost by equal averaging,
lost none, and added one visibility-100 GT through a borderline IoU shift
(0.489 to 0.506). It did not improve R20/R40/R70. Sequence-bootstrap recall
difference C-A was +0.0118 with 95% interval [0.0000, 0.0380]. AP75 decreased.
Mean active gate area was 77.5%, but 44/85 GT centers had zero source weight;
the only added GT also had zero center weight. This is not evidence that an
extra view revealed an occluded person.

Selective runtime was 1.384 s/group and peak MPS driver allocation 2.26 GiB,
versus 0.461 s/group single-view. Conclusion: selective fusion prevents damage
but provides no demonstrated meaningful multi-view gain on ForestPersons.
Stop further ForestPersons homography-gate tuning and prioritize geometry-aware
AOS data with camera pose/calibration and official rectification metadata.

Artifacts:

- `docs/reports/dinov3_alignment_aware_selective_multiview_benchmark49_2026-10-17.md`
- `scripts/evaluate_dinov3_selective_multiview_fusion.py`
- `scripts/summarize_dinov3_selective_multiview_fusion.py`
- `outputs/multiview/forestpersons_val_benchmark49_selective_seed20261017_rerun1/`

## 2026-10-17 — ForestPersons Train5000 Multi-View Training Audit

Audited the existing train5000 subset for learnable three-view fusion without
training or downloads. Group qualification used split-qualified filenames,
sequence/frame metadata and unchanged benchmark49 ORB/RANSAC checks. The 228
qualified groups were frozen and hashed before annotations were opened.

Results:

- 5,000 readable images from 258 sequence folders;
- 2,302 metadata-eligible references and 12,022 possible offset triplets;
- 228 registration-qualified references across 87 sequences;
- 145 frame-disjoint groups containing 208 reference people;
- visibility 20/40/70/100 = 49/47/55/57;
- 144/208 people have projected annotation IoU >=0.50 in at least one source,
  76/208 in both, and 64/208 in neither;
- no train5000 sequence overlap with benchmark49 or pilot8.

A frozen eligibility list was partitioned by sequence with post-selection
visibility stratification. The proposed pilot split has 112 training groups
from 67 sequences and 160 people (38/36/42/44), plus 33 validation groups from
20 sequences and 48 people (11/11/13/13). Sequence and split-qualified image
overlap are both zero. ForestPersons lacks site IDs and track identities, so
site independence and same-person correspondence cannot be confirmed.

Recommended pilot architecture: shared frozen DINOv3 ViT-S + frozen q/v LoRA,
fixed feature warping, a roughly 37k-parameter shared local source gate with a
0.50 total source-weight cap and exact invalid-source fallback, followed by the
frozen trained FCOS head. Cache the LoRA features, train only fusion for 10
epochs, and use the existing FCOS losses. This is feasible on the M4 16 GB but
is exploratory; benchmark49 is not an untouched final test. If the gate only
reproduces reference performance, stop ForestPersons fusion and move to AOS
geometry.

Artifacts:

- `docs/reports/forestpersons_train5000_multiview_training_feasibility_2026-10-17.md`
- `scripts/audit_forestpersons_train5000_multiview.py`
- `scripts/analyze_forestpersons_train5000_multiview_correspondence.py`
- `scripts/design_forestpersons_multiview_sequence_split.py`
- `outputs/multiview/forestpersons_train5000_multiview_audit_seed20261017/`

## 2026-10-17 — Learnable DINOv3 Multi-View Fusion Pilot

Completed the single approved trainable-fusion pilot using the frozen audited
split: 112 training groups from 67 sequences and 33 validation groups from 20
sequence-disjoint sequences. The shared local gate has 37,377 trainable
parameters; DINOv3, rank-4 q/v LoRA, and FCOS remained frozen. The MPS smoke
verified finite gradients, an optimizer update confined to the gate, unchanged
FCOS weights, and exact invalid-mask reference fallback.

Training used AdamW LR 3e-4 for 10 epochs (280 optimizer steps). Epoch 1 was
selected by the predeclared AR@100/recall/FP criterion. On the 33-group/48-GT
validation split at confidence 0.55:

- single: recall 0.8542, R20 0.8182, FP/image 0.1818, AP 0.6134, AR@100 0.7021;
- equal mean: recall 0.6667, R20 0.4545, FP/image 0.3636, AP 0.3246, AR@100 0.5125;
- fixed selective: recall 0.8125, R20 0.7273, FP/image 0.1818, AP 0.5918, AR@100 0.7000;
- learned selective: recall 0.8542, R20 0.8182, FP/image 0.1818, AP 0.6132, AR@100 0.7021.

Learned fusion rescued zero GT and lost zero versus single view. Mean source
weight was only 0.0168 at the selected epoch. It prevented feature corruption
but provided no detection gain. Gate training took 33.11 s; peak MPS driver
memory was 1.10 GiB during training and 2.26 GiB during feature extraction.
The validation sequences are held out from gate training but were previously
seen by the train5000 detector, so this is exploratory rather than independent.

Decision: stop ForestPersons multi-view fusion tuning. The next research phase
is official AOS geometry-aware multi-view work with calibration/pose metadata
and a genuinely scene-disjoint evaluation.

Artifacts:

- `docs/reports/dinov3_learnable_multiview_fusion_train112_2026-10-17.md`
- `scripts/train_dinov3_learnable_multiview_fusion.py`
- `scripts/summarize_dinov3_learnable_multiview_fusion.py`
- `outputs/multiview/forestpersons_learnable_fusion_train112_seed20261017/`

## 2026-10-18 — Official AOS Dataset and Geometry Audit

Completed a no-download audit of Zenodo records 4024677 and 6382373, the
search-and-rescue paper, and the official JKU-ICG/AOS `stable_release` branch.
ZIP inventories were inspected through central-directory byte ranges; only
small metadata/sample entries were read to verify schemas and dimensions.

Verified that `RAW_lowresRGB.zip` is 4.206 GiB and expands to 9.586 GiB. It
contains 18 flights, 6,271 rectified 512x512 RGB frames, corresponding thermal
variants, per-frame RGB/thermal pose JSON, COLMAP reconstructions, KML tracks,
camera calibration and rectification material. The RGB/thermal integral-image
supplement is 4.689 GiB and expands to 4.716 GiB; it contains 9,612 labeled RGB
and 9,612 corresponding thermal 512x512 integral products. These are augmented
products, not independent scenes.

The paper's original labels were 3D polygonal contours and were projected to
single views, but the public archives visibly expose derived 2D YOLO boxes.
Prepared single-view labels in `YOLO.zip` are for thermal frames; directly
labeled raw RGB frames and a standalone original 3D-contour file were not found
in the archive inventories. A fair paired RGB comparison therefore requires a
verification gate for virtual-camera reproduction and label projection.

Recommended Stage 1 download, pending approval: `RAW_lowresRGB.zip` plus
`Integral Images.zip`, exactly 8.895 GiB transferred, 14.302 GiB extracted and
23.197 GiB archive-plus-extracted peak; reserve at least 30 GiB. Current free
space was approximately 131 GiB. Defer the 7.409-GiB legacy `YOLO.zip` and the
44.388-GiB high-resolution RGB archive. The current JKU repository code is
non-commercial research/evaluation licensed, unlike the CC BY 4.0 Zenodo data;
company/supervisor confirmation is required before reusing repository code.

Artifact:

- `docs/reports/aos_dataset_geometry_multiview_audit_2026-10-18.md`

## 2026-10-19 — AOS Stage 1 Download and Geometry/Annotation Verification

Downloaded only the approved official archives: `RAW_lowresRGB.zip`
(4,516,263,778 bytes) and `Integral Images.zip` (5,034,548,706 bytes). Both
official MD5 hashes matched and both archives passed `unzip -tq`. Archives were
retained after extraction; high-resolution RGB and `YOLO.zip` were not
downloaded. Approximately 107 GiB remains free.

Verified 18 scenes with 6,271 rectified RGB, 6,271 original thermal and 6,271
rectified thermal frames. Every frame maps exactly to a released pose; all
RGB/thermal pose counts match, and the fixed rig transform is stable to
`5.995e-15`. Verified 9,612 RGB and 9,612 thermal integral products and their
labels. RGB/thermal label pairs are byte-identical, and every canonical scene
label count matches the paper (37 train, 5 validation, 57 test people).

For F0, a pose/registration-selected three-view example confirmed overlapping
visual coverage. Two source-to-reference ORB/RANSAC registrations had 11 and
53 inliers with median errors 0.83 and 1.41 px. These are background/canopy
alignment diagnostics only and do not establish person or ground-plane
correspondence.

The release contains no direct raw-RGB person labels, original 3D contours, or
the exact virtual-camera/DEM configuration needed to map raw/fused outputs to
official integral-image labels. Raw-RGB and geometry-fusion recall therefore
remain blocked; official RGB/thermal integral labels are valid. Next action:
request the original 3D contours and exact integral-generation geometry from
the AOS authors before running the paired DINOv3 A/B/C experiment.

Artifacts:

- `docs/reports/aos_stage1_download_geometry_annotation_verification_2026-10-19.md`
- `scripts/audit_aos_stage1.py`
- `data/aos/README.md`
- `outputs/aos/stage1_verification/`

## 2026-10-19 — AOS RGB Integral Zero-Shot DINOv3 Evaluation

Ran the frozen ForestPersons DINOv3 ViT-S/16 rank-4 q/v LoRA + stride-16
FCOS checkpoint on one predeclared canonical RGB integral product per official
AOS test scene (10 images, 57 repeated-scene-independent GT people). No train
or validation products, threshold tuning, downloads, or model changes were
used. Frozen settings were short side 672, confidence 0.55, prediction floor
0.001, and NMS IoU 0.50.

At IoU 0.50: 2 TP, 12 FP, 55 FN, recall 0.0351, precision 0.1429,
FP/image 1.20, AP50 0.0357, and AR@100 at IoU 0.50 0.1930. Standard COCO
AR@100 averaged over IoU 0.50:0.95 was 0.0474. At the separately labeled
IoU 0.25 context protocol: 7 TP, 7 FP, 50 FN, recall 0.1228. This is a
zero-shot RGB-integral cross-dataset result and is not directly comparable to
the paper's trained thermal-integral detector.

Artifacts:

- `scripts/evaluate_aos_rgb_integral_zero_shot.py`
- `outputs/aos/rgb_integral_zero_shot_canonical_test_20261019/`

## 2026-10-19 — AOS RGB Integral Zero-Shot Failure Diagnostic

Reproduced all 830 saved post-NMS predictions exactly and audited raw FCOS,
top-300, NMS, and fixed-confidence stages without tuning. Image/label pairing,
512-to-672 scaling, and preprocessing are correct. Of 57 GT, 31 have no raw
IoU>=0.50 candidate, 8 valid candidates are lost at top-300, 7 at NMS, 9 fall
below confidence 0.55, and 2 remain detected. The dominant issue is
cross-domain localization, compounded by ranking/NMS, not coordinate scaling.
Next: verify the exact AOS virtual-camera/DEM/3D-label mapping on train/valid
scenes before implementing geometry-aware DINOv3 feature fusion.

Artifacts:

- `docs/reports/aos_rgb_integral_zero_shot_failure_diagnostic_2026-10-19.md`
- `scripts/diagnose_aos_rgb_integral_zero_shot.py`
- `outputs/aos/rgb_integral_zero_shot_canonical_test_20261019/diagnostics/`

## 2026-10-19 — AOS F8 Geometry Feasibility

Verified on forest training scene F8 that released RGB poses reproduce COLMAP
world-to-camera transforms to within `3.14e-9`; rectified intrinsics are
`fx=fy=538.947368`, `cx=cy=256` at `512x512`. Three neighboring RGB views
registered reliably in image space (124/156 RANSAC inliers; 1.37/1.09 px
median errors). Exact official virtual-camera reprojection is blocked because
the downloaded release lacks the F8 DEM/OBJ, its COLMAP-frame transform, and
the exact virtual-camera/focal-surface configuration. No test data, detection,
training, or downloads were used.

Artifacts:

- `docs/reports/aos_geometry_feasibility_f8_2026-10-19.md`
- `scripts/validate_aos_f8_geometry.py`
- `outputs/aos/geometry_feasibility_f8_20261019/`

## 2026-10-19 — Repository Review Preparation

Added `docs/CODE_REVIEW_GUIDE.md` with the maintained DINOv3, LoRA, FCOS,
evaluation, and multi-view execution flow plus a five-day study plan. Added a
non-destructive cleanup candidate list; no artifacts were deleted or moved.
Updated README navigation and documented `PYTHONPATH="$PWD/src:$PWD"` for the
learnable fusion entry point. Focused multi-view tests passed (18/18).

## 2026-10-20 — DTSS Real-Image Pilot Label Audit

Stopped the requested ForestPersons person-present/person-absent DTSS pilot at
the predeclared label-validity gate. The COCO splits contain 13 zero-box train
images and 7 zero-box test images, but no exhaustive-annotation or confirmed
absence field, so these records were not treated as negatives. The official
paper documents a separate 193-image verified no-human directory,
`379_FPV_No_Person_summer_forest`, but it is not present under local `data/`.
No model code, training, inference, or checkpoints were changed.

Artifact:

- `docs/reports/dtss_real_image_pilot_feasibility_2026-10-20.md`

## 2026-10-20 — DTSS ForestPersons Detection Pilot

Implemented an isolated 35,713-parameter image patch embedding + one-block
Spiking Transformer + dense objectness/box head. A four-image overfit gate
passed (loss 1.2160 to 0.00834), and matched Fixed-T/learned-DTSS runs completed
on 32 train and 16 validation images. At confidence 0.05, Fixed T achieved
AP50 0.0004, recall 0.0625, R20 0, and 25.06 FP/image; learned DTSS achieved
AP50 0.0011, recall 0.1250, R20 0, and 25.63 FP/image. All learned timestep
parameters changed, but every mask remained at 4/4 active steps. These are
inconclusive feasibility results, not a detector comparison. Focused DTSS tests
passed (17/17). The first output without normalized annotation metadata is
preserved but explicitly invalid; `rerun1` is canonical.

Artifacts:

- `src/forestpersons/dtss_detector.py`
- `scripts/run_dtss_forestpersons_detection_pilot.py`
- `tests/test_dtss_detector.py`
- `docs/reports/dtss_forestpersons_detection_pilot_2026-10-20.md`
- `outputs/dtss_detection/train32_val16_seed20261020_rerun1/`

## 2026-10-20 — AOS Multimodal/Multi-View Feasibility

Audited F0, F8, and O6 using only downloaded official metadata and images.
Same-index RGB/thermal pose pairs have a constant relative transform to within
`6.0e-15`; one-slot shifted pairing does not. The released model co-locates the
cameras and specifies a constant 0.8896-degree rotation under common rectified
intrinsics, enabling a reproducible rotation homography while not proving exact
physical pixel registration. Six metadata-selected RGB overlaps passed the
existing ORB/RANSAC checks. Raw frames still lack person boxes; direct labels
are valid only for official RGB/thermal integral products. Recommended next is
a frozen-DINOv3 feature-correspondence pilot on canonical paired integral
images before implementing any fusion.

Artifacts:

- `scripts/audit_aos_multimodal_feasibility.py`
- `docs/reports/aos_multimodal_multiview_feasibility_2026-10-20.md`
- `outputs/aos/multimodal_feasibility_20261020_rerun1/`

## 2026-10-20 — AOS Frozen DINOv3 Correspondence Prepared

Implemented, but did not execute, a frozen DINOv3 RGB-thermal patch-feature
correspondence experiment for all 18 official canonical integral-image pairs.
The protocol measures same-location cosine, fixed 3x3 local correspondence,
global patch retrieval, person/background patch similarity, and a predeclared
wrong-scene control. It loads the existing ViT-S/16 LoRA checkpoint, freezes
the backbone, and does not use the FCOS head or implement fusion. Three focused
synthetic tests passed; syntax validation passed. No AOS inference or metrics
were produced in this task.

Artifacts:

- `src/forestpersons/aos_correspondence.py`
- `scripts/evaluate_aos_dinov3_rgb_thermal_correspondence.py`
- `tests/test_aos_correspondence.py`
- `docs/reports/aos_dinov3_rgb_thermal_correspondence_implementation_2026-10-20.md`

## 2026-10-20 — AOS RGB/Thermal Detection Comparison Prepared

Prepared, but did not execute, a matched frozen-feature comparison of RGB-only,
thermal-only, and fixed mean RGB/thermal fusion. Official TRAIN/VALID/TEST
scenes are disjoint and paired RGB/thermal labels are byte-identical. The
deterministic protocol selects 224/32/10 paired products with 1,184/160/57 box
instances. However, the augmented TRAIN and VALID products represent only 37
and 5 unique people, so this is a limited feasibility experiment. All arms use
the same frozen ForestPersons DINOv3 ViT-S/16 + LoRA encoder and identically
initialized fresh FCOS heads; only O6 validation selects operating thresholds,
and canonical TEST scenes remain untouched. Four focused tests passed. No
features were extracted and no training or evaluation was run.

Artifacts:

- `src/forestpersons/aos_multimodal_detection.py`
- `scripts/run_aos_dinov3_multimodal_detection.py`
- `tests/test_aos_multimodal_detection.py`
- `docs/reports/aos_dinov3_rgb_thermal_detection_preparation_2026-10-20.md`

## 2026-10-20 — AOS Thermal vs Mean-Fusion Result Diagnosis

Analyzed the completed canonical TEST run entirely from saved post-NMS
predictions. At the validation-locked 0.70 thresholds, thermal detected 26/57
people while mean fusion detected 5/57, with both producing two false
positives. Fusion lost 21 thermal true positives and gained none. Eighteen lost
GTs still had a valid fusion candidate at IoU >= 0.50 whose score was below
0.70; two had best saved IoU between 0.25 and 0.50, and one had no useful
nearby saved candidate. Across thermal-detected GTs, fusion reduced the best
candidate score by 0.282 on average. All ten scene overlays and per-GT
localization diagnostics were saved. Because the dumps contain only post-NMS
top-100 candidates above 0.001, pre-NMS/top-k/NMS attribution is unavailable.

Artifacts:

- `scripts/analyze_aos_multimodal_detection_results.py`
- `docs/reports/aos_thermal_vs_mean_fusion_analysis_2026-10-20.md`
- `outputs/aos/dinov3_rgb_thermal_detection_20261020/analysis_thermal_vs_mean_fusion_20261020/`

## 2026-10-20 — AOS Thermal-Weighted Fusion Prepared

Extended the established cached-feature workflow with fixed thermal-weighted
fusion at alpha 0.75 and 0.90 while preserving all original arms and defaults.
The controlled run retrains fresh, identically initialized FCOS heads for
thermal-only and both weighted arms. O6 VALID exclusively selects each
threshold and the preferred arm before canonical TEST evaluation; evaluation
can require this persisted selection record. Four focused tests passed and the
CLI compiled. Per instruction, no training or evaluation was executed.

Artifacts:

- `src/forestpersons/aos_multimodal_detection.py`
- `scripts/run_aos_dinov3_multimodal_detection.py`
- `tests/test_aos_multimodal_detection.py`
- `docs/reports/aos_thermal_weighted_fusion_experiment_preparation_2026-10-20.md`

## 2026-10-20 — DTSS train5000/val600 Full-Run Infrastructure Prepared

Prepared a resumable 20-epoch MPS runner for matched Fixed-T=4 and learned-DTSS
arms without changing the detector architecture or pilot. It saves atomic
per-epoch model/optimizer checkpoints and evaluates AP50, AR@100, recall,
R20, precision, FP/image, and active timesteps on val600 after completion.
Image-ID-based loading verified 5,000/6,415 train images/annotations and
600/749 evaluable validation images/annotations, excluding one `unknown_0`
annotation; split-qualified overlap is zero. Sixteen focused tests passed. No
training was run and no full-run output directory was created.

Artifacts:

- `scripts/train_dtss_forestpersons_full.py`
- `tests/test_dtss_detector.py`
- `docs/reports/dtss_train5000_val600_training_readiness_2026-10-20.md`

## 2026-10-21 — Frozen DINOv3 MVR + FCOS Prepared

Implemented, but did not run, a matched train5000/val600 comparison between
the canonical frozen final-layer DINOv3 FCOS head and a 398,976-parameter
multi-layer/multi-resolution residual readout feeding the same FCOS head. The
MVR arm uses frozen blocks 3/6/9 plus the existing block-12 cache, with native,
2x, and half-resolution context. Its zero-initialized residual exactly matches
the baseline feature at initialization; both FCOS heads share an identical
fresh state and established 20-epoch settings. New extraction, resumable
training, and paired evaluation CLIs were added. Six focused tests passed. No
features were extracted and no training/evaluation outputs were created.

Artifacts:

- `src/forestpersons/dinov3_detector.py`
- `scripts/cache_dinov3_mvr_features.py`
- `scripts/train_dinov3_mvr_fcos.py`
- `scripts/evaluate_dinov3_mvr_fcos.py`
- `tests/test_dinov3_mvr.py`
- `docs/reports/dinov3_frozen_mvr_fcos_training_preparation_2026-10-21.md`

## 2026-10-22 — Frozen DINOv3 MVR Completed and ANN2SNN Pilot Prepared

The matched train5000/val600 experiment completed. Baseline FCOS achieved AP
0.3267, AP50 0.7915, AP75 0.2022, and AR@100 0.4550. MVR + FCOS improved these
to AP 0.3623, AP50 0.8162, AP75 0.2675, and AR@100 0.4900. At the exploratory
0.15 FP/image budget, baseline recall/R20 were 0.6916/0.4425 and MVR recall/R20
were 0.7210/0.4885.

Prepared a bounded hybrid ANN2SNN inference pilot without running detector
evaluation. Frozen signed DINOv3 features remain analog; deterministic
train-feature calibration converts only the six MVR ReLU sites to soft-reset IF
rate codes at T=4/8/16. Residual normalization, the GroupNorm/GELU FCOS tower,
classification/centerness, box regression, decoding, and NMS remain analog.
Spike activity is reported only as an activity proxy, never as measured energy.
Seventeen focused MVR, ANN2SNN, and evaluation tests passed, including MPS.

Artifacts:

- `src/forestpersons/dinov3_ann2snn.py`
- `scripts/evaluate_dinov3_mvr_ann2snn.py`
- `tests/test_dinov3_ann2snn.py`
- `docs/reports/dinov3_mvr_ann2snn_pilot_preparation_2026-10-22.md`
- `outputs/dinov3_mvr/evaluation_val600_threshold_sweep_20261022`

## 2026-10-22 — MVR ANN2SNN Pilot Sampling Audit

Audited the completed 100-image hybrid ANN2SNN pilot. Its manifest-prefix
sampling selected only the first visibility-20 block: 100 images, 116 R20 GT,
and no R40/R70/R100 GT. This explains why overall recall equaled R20 for each
mode. The modes did not have identical recall (ANN 0.6034, T4 0.4569, T8
0.5862, T16 0.6207). The ANN pilot's 9,213 saved detections exactly matched the
same image IDs in the prior val600 MVR prediction artifact. Its AP50 0.6151
versus full-val600 0.8162 is therefore a hard-stratum sampling effect, not an
inference or metric error.

Added opt-in deterministic visibility-stratified evaluation, full R20/R40/R70/
R100 reporting, and exact reuse of the original train-only calibration
thresholds. Original outputs and default prefix behavior remain unchanged.

Report: `docs/reports/dinov3_mvr_ann2snn_pilot_audit_2026-10-22.md`.

## 2026-10-22 — MVR Hybrid ANN2SNN val600 Completed

Evaluated the unchanged trained MVR + FCOS checkpoint on all 600 val600 images
using the original train-only calibration and fixed confidence 0.63. ANN AP50/
recall/R20 were 0.8162/0.8077/0.5862. Hybrid SNN results were: T4
0.7622/0.7156/0.4425, T8 0.8002/0.7891/0.5632, and T16
0.8083/0.7997/0.5862. T16 retained 99.0% of ANN AP50 and matched ANN R20, but
was 3.77x slower in the dense MPS simulation. Activity ratios ranged from
0.0246 to 0.0356 and are not hardware energy measurements.

The GitHub-safe summary is
`docs/reports/dinov3_mvr_ann2snn_val600_2026-10-22.md`; raw checkpoints,
predictions, caches, and full output directories remain local and excluded from
version control.

## 2026-10-22 — MVR Native Readout Ablation Implemented

Added an optional `mvr_native` arm between the unchanged final-layer baseline
and full native/fine/coarse MVR. The 197,248-parameter native readout projects
blocks 3/6/9/12 at the original patch grid and adds a zero-initialized residual
to block 12; together with FCOS it has 721,894 trainable parameters. Existing
baseline and full-MVR checkpoint state dictionaries strict-load unchanged.

Focused MVR/ANN2SNN tests passed 14/14 and the maintained suite passed 190 with
3 skipped. A two-image real-cache MPS forward/backward smoke produced finite
losses 1.25248 and 1.04025, nonzero projection gradients after the first update,
0.927 s runtime, and 1.043 GiB observed driver memory. No checkpoint or
training output was written and full training was not started.

The trainer and evaluator now support the three-arm comparison while preserving
legacy two-arm behavior. Exact non-overwriting commands are documented in
`docs/reports/dinov3_mvr_native_ablation_implementation_2026-10-22.md`.

## 2026-10-23 — MVR Native Readout Ablation Completed

Completed the matched 20-epoch `mvr_native` train5000 run and three-arm val600
evaluation. Native multi-layer readout achieved AP 0.3303, AP50 0.7926, AP75
0.2082, and AR@100 0.4615, compared with baseline 0.3267/0.7915/0.2022/0.4550
and full MVR 0.3623/0.8162/0.2675/0.4900. At the exploratory 0.425 FP/image
budget, recall/R20 were baseline 0.8198/0.6207, native 0.8318/0.6322, and full
MVR 0.8278/0.6092.

Native training loss fell from 0.85827 to 0.61632 over 20 epochs in 7,511.16 s
(2 h 05 m 11 s). The ablation shows that native-grid intermediate layers yield
only small AP/AR gains; most full-MVR improvement, especially AP75, comes from
the added fine/coarse multi-resolution context. Operating points are
exploratory because thresholds were selected on val600.

Artifacts and interpretation are recorded in
`docs/reports/dinov3_mvr_native_ablation_results_2026-10-23.md`.

Repeated the exact three-arm cached-feature evaluation into the separate
`evaluation_val600_readout_ablation_seed20261012_rerun1` directory. All three
prediction JSON files, the confidence sweep, and matched-budget CSV matched the
original byte-for-byte; metric values were exact after excluding runtime-only
fields. No model was retrained and no prior output was overwritten.

## 2026-10-23 — Full MVR Label-Efficiency Study Prepared

Prepared, but did not train, a controlled Full MVR label-efficiency study using
exact nested train100/train400/train1000/train5000 prefixes. The historical
train400 was not nested (397/400 overlap with train5000), and naive train5000
prefixes were visibility-biased, so a deterministic visibility-interleaved,
sequence-folder-round-robin order was created from exactly the existing
train5000 pool.

The subsets contain 141/519/1300/6415 annotations and 89/222/258/258 sequence
folders. Each has exactly 25/100/250/1250 target images per visibility. Train
and val have zero filename and zero sequence-folder overlap; 45 split-local
numeric image IDs overlap and are deliberately not used for identity. All
5,000 images and both 5,000-item feature caches were verified present.

The trainer now supports an explicit expected sample count and records strict
manifest, sample-count, FCOS-initialization, and full-model-initialization
metadata for resume/evaluation checks. A thin evaluator reuses the canonical
val600 metric implementation. Focused tests and exact non-overwriting commands
are documented in
`docs/reports/dinov3_mvr_label_efficiency_readiness_2026-10-23.md`.

## 2026-10-23 — Full MVR Label-Efficiency Study Completed

Completed matched 20-epoch Full MVR training on exact nested train100/400/1000/
train5000 subsets and evaluated all four checkpoints on val600. All runs used
the same FCOS and complete-model initialization hashes and had finite 20-epoch
histories.

AP increased monotonically from 0.0844 to 0.1735 to 0.2673 to 0.3353; AP75 from
0.0151 to 0.0547 to 0.1290 to 0.2169; and AR@100 from 0.2430 to 0.3387 to
0.4099 to 0.4780. At the exploratory 0.425 FP/image budget, recall increased
from 0.3231 to 0.5607 to 0.7250 to 0.8224, while R20 increased from 0.1264 to
0.2644 to 0.4713 to 0.5977.

Training runtimes were 165/612/1665/8119 seconds with approximately 1.10 GiB
peak MPS driver memory. The trend supports additional seeds, but the experiment
uses one seed, fixed epochs imply different optimizer-step counts, val600 is a
reused pilot subset, and train1000 already spans all 258 training sequences.
The matched train5000 AP is also 0.0270 below the earlier differently ordered
Full MVR run, demonstrating order sensitivity.

Full results and limitations are documented in
`docs/reports/dinov3_mvr_label_efficiency_results_2026-10-23.md`.

## 2026-10-23 — Frozen versus LoRA Full MVR Experiment Prepared

Prepared the matched online Experiment 3 infrastructure without starting
training. Both arms strict-load the same strongest completed Full MVR + FCOS
checkpoint (AP 0.3623) and use the same train5000 manifest, two epochs, image
order, losses, accumulation, optimizer-step budget, and val600 protocol. The
control trains only the 923,622-parameter MVR/FCOS head with DINOv3 frozen; the
experimental arm additionally trains 73,728 fresh rank-4 q/v LoRA parameters.

Added differentiable online extraction for blocks 3/6/9/12, an overwrite-safe
resumable trainer, and an evaluator that rejects mismatched initialization,
manifest, settings, optimizer steps, or per-epoch image order. Focused LoRA/MVR
and label-efficiency tests passed 25/25, both CLI entry points import successfully, and the actual
initial checkpoint strict-loaded. No training, inference, cache generation,
commit, or push occurred. Commands, estimates, and limitations are in
`docs/reports/dinov3_mvr_frozen_vs_lora_readiness_2026-10-23.md`.

## 2026-10-23 — Frozen versus LoRA Full MVR MPS Smoke Passed

Added a non-resumable `--smoke-optimizer-steps` mode that preserves the full
Experiment 3 configuration but writes only `smoke.pt` and
`smoke_summary.json`; it never writes `latest.pt` or `final.pt`. Two matched
MPS runs processed 8 real train5000 images and performed 2 optimizer steps.

Frozen and fresh-LoRA losses were finite at 0.632151 and 0.635843. Runtime was
6.51/11.25 seconds and observed peak MPS driver memory was 1.69/5.56 GiB. No
gradient clipping occurred. All 32 MVR/FCOS tensors received nonzero gradients
and changed in both arms. In the LoRA arm, 24/48 adapter gradients were nonzero
at step 1 as expected from zero-initialized B matrices; all 48 were nonzero at
step 2, and all 24 B matrices changed. Sample-order hashes matched exactly.

Focused tests passed 26/26. Full training was not started. Commands and artifacts
are documented in
`docs/reports/dinov3_mvr_frozen_vs_lora_mps_smoke_2026-10-23.md`.

## 2026-10-24 — Comprehensive Evidence Audit and Experiment 3 Results

Completed a documentation-only audit of the repository registry, reports, and
saved metrics under `$LOGXY_ARTIFACT_ROOT`. No training, inference,
downloads, checkpoint changes, or Git operations were performed.

The matched Frozen-versus-LoRA Full-MVR continuation has now completed and the
registry was corrected from `prepared` to `completed`. Both arms continued for
two epochs from the same trained Full-MVR checkpoint on the same ordered
train5000 stream. Frozen AP/AP50/AP75/AR@100 were
0.3533/0.8082/0.2362/0.4846; LoRA achieved
0.3652/0.8144/0.2722/0.4873. At the exploratory 0.425 FP/image budget, frozen
recall/R20 were 0.8505/0.6264 at 0.4167 FP/image, while LoRA reached
0.8531/0.6552 at 0.4000 FP/image. Frozen and LoRA training took 4,916 and
13,232 seconds with 2.33 and 11.89 GiB observed peak MPS driver memory.

Added missing registry records for completed DTSS train5000 work and AOS
integral-image/RGB-thermal studies. The audit also records the corrected
image-ID-safe train5000 annotation count of 6,415 versus a historical
YOLO-conversion artifact count of 6,431. The difference is preserved as a
reproducibility limitation.

The complete supervisor-facing synthesis, protocol boundaries, evidence paths,
and prioritized next experiments are in
`docs/reports/logxy_comprehensive_experiment_comparison_2026-10-24.md`.

## 2026-10-24 — GitHub Release Preparation

Prepared the code/documentation tree for manual GitHub review without staging,
committing, pushing, moving, or deleting files. Expanded `.gitignore` coverage
for datasets, generated outputs, model/cache formats, archives, credentials,
experiment trackers, profiler traces, and machine-local files while retaining
lightweight subset-manifest exceptions. Expanded `README.md` with the actual
research pipeline, datasets, verified results, environment, artifact-root
convention, reproducible MVR commands, evaluation protocol, and limitations.

Sanitized personal absolute paths in public project documentation by using
`$LOGXY_REPO` and `$LOGXY_ARTIFACT_ROOT`; intentional Colab
`/content/drive/...` paths remain. Updated
`docs/GITHUB_RELEASE_CHECKLIST.md` with publication blockers and exact manual
review commands. No training, inference, full test run, or artifact mutation
was performed.

## 2026-10-25 — Frozen versus LoRA Full MVR Final Paired Analysis

Verified the completed matched train5000 continuation and val600 evaluation
without retraining or rerunning inference. Both checkpoints use DINOv3 ViT-S,
Full MVR layers 3/6/9/12, the same initial head, manifest, image order, and
2,500 optimizer steps. A split-qualified filename audit found zero train5000/
val600 overlap.

At the exploratory FP/image <= 0.425 operating points, Frozen produced 637 TP,
250 FP, and 112 FN (recall 0.8505, R20 0.6264), while LoRA produced 639 TP,
240 FP, and 110 FN (recall 0.8531, R20 0.6552). Paired matching found 11
LoRA-only and 9 Frozen-only GT detections; the LoRA net gain was +5 at
visibility 20, -2 at visibility 40, -2 at visibility 70, and +1 at visibility
100. LoRA improved AP/AP75 to 0.3652/0.2722 from 0.3533/0.2362, but one seed,
a continuation protocol, and val600-selected thresholds make the final decision
**INCONCLUSIVE**, not a validated superiority claim.

Added the offline-only paired analyzer and focused tests. Machine-readable
per-GT, per-image, false-positive, and visualization outputs are under
`$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/frozen_vs_lora/error_analysis_val600_seed20261012_20261025_final/`.
The complete report is
`docs/reports/dinov3_mvr_frozen_vs_lora_final_comparison_2026-10-25.md`.

## 2026-10-26 — Full-MVR Confidence Calibration and Reranking

Completed a no-training post-processing study for Frozen and LoRA Full-MVR
FCOS. A new raw-candidate exporter reproduced historical val600 predictions
exactly on ten images for both checkpoints before exporting calibration200 and
the image-disjoint holdout1200. The experiment tested unchanged scoring,
class-only and weaker-centerness ranking, top-k 600, NMS 0.60, linear Soft-NMS,
and a lightweight local-overlap consensus score.

Calibration selected the unchanged baseline for Frozen and local consensus for
LoRA. On the locked holdout, LoRA consensus rescued four GT and lost one, but
added 28 false positives and exceeded the 0.425 FP/image constraint (0.4867
versus baseline 0.4633). Recall changed from 0.8535 to 0.8556 and R20 from
0.6804 to 0.6833; the paired 95% recall-difference interval was
[-0.0007, +0.0054]. A post-hoc matched-budget diagnostic showed a small gain,
but it is test-set tuned and not independent. Decision: **NO-GO** for further
post-processing tuning.

New code and tests are `src/forestpersons/mvr_postprocessing.py`,
`scripts/export_dinov3_mvr_raw_candidates.py`,
`scripts/analyze_dinov3_mvr_postprocessing.py`, and
`tests/test_mvr_postprocessing.py`. Canonical outputs are under
`$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/postprocessing_20261025/calibration200_holdout1200_analysis_canonical/`.
The report is `docs/reports/dinov3_mvr_postprocessing_2026-10-26.md`.

## 2026-10-26 — Full-MVR Tiled Inference

Completed an inference-only overlapping-tile study for the Frozen and LoRA
Full-MVR FCOS checkpoints. Added reusable 2x2/3x3 grid generation, tile-local
to full-image box mapping, clipping, global NMS/merging, focused tests, a tiled
prediction exporter, and a calibration/locked-holdout analyzer. Twenty-one
focused compatibility and evaluation tests passed.

Calibration200 selected 2x2 over 3x3 for both arms, but both tiled methods were
already much weaker than full-image inference. At the locked calibration
thresholds on holdout1200, Frozen full/2x2/full+2x2 recall was
0.8480/0.5086/0.6899 and R20 was 0.6569/0.3255/0.4223. LoRA values were
0.8535/0.5065/0.7098 and 0.6804/0.3372/0.4780. Full-image FP/image drifted
above 0.425 (0.4458 Frozen; 0.4633 LoRA), while tiled/combined modes met the
budget only at the much higher calibration-selected threshold 0.77.

LoRA full+2x2 recovered 27 GT but lost 237 relative to full image; its paired
recall difference was -0.1436 with 95% CI [-0.1639, -0.1234]. It was 4.85x
slower than full-image MPS inference. Decision: **NO-GO**. Tiling reduces AP,
AR, overall recall, and heavy-occlusion recall while adding substantial latency.
The full report is
`docs/reports/dinov3_mvr_tiled_inference_2026-10-26.md`; canonical outputs are
under `$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/tiled_inference_20261026/calibration200_holdout1200_locked_analysis_rerun1/`.

## 2026-10-26 — Satellite versus Web DINOv3 Compatibility Audit

Verified the official Meta checkpoint matrix before implementing another
ForestPersons experiment. SAT-493M provides ViT-L/16 and ViT-7B/16 only; there
is no official satellite ViT-S/16 checkpoint compatible with the current
21M-parameter web ViT-S/16 MVR-FCOS detector. A direct weight swap would be
invalid because ViT-L has 24 blocks and 1024-dimensional tokens, versus 12
blocks and width 384 for ViT-S.

The smallest fair alternative is a fresh frozen ViT-L/16 comparison using
`facebook/dinov3-vitl16-pretrain-lvd1689m` and
`facebook/dinov3-vitl16-pretrain-sat493m`, with matched new 1024-input MVR-FCOS
heads and official domain-specific normalization. Existing ViT-S checkpoints
and caches cannot initialize this comparison. Short-side-672 four-layer ViT-L
caches are estimated at about 165 GB per backbone for train5000,
calibration200, and holdout1200; short-side 336 is about 41 GB per backbone but
does not match the established 672 protocol.

No weights were downloaded and no code, tests, training, or evaluation were
run. The requested ViT-S experiment is **blocked**; the matched ViT-L design is
prepared pending explicit approval, gated-weight access, license review, and a
storage/resolution decision. See
`docs/reports/dinov3_satellite_vs_web_mvr_feasibility_2026-10-26.md`.

## 2026-10-26 — ANN2SNN V2 Completed (NO-GO)

Completed the calibration200/locked-holdout1200 hybrid conversion benchmark.
Only six Full-MVR ReLU sites were converted; DINOv3, FCOS normalization/GELU,
classification, centerness, analog box regression/decoding, and NMS remained
analog. Calibration-selected thresholds were applied unchanged to holdout1200.

At the nominal 0.425 operating target, ANN achieved AP 0.3571, AP75 0.2524,
AR@100 0.4782, recall 0.8248, R20 0.6012, and 0.4358 actual FP/image. T=1,
T=2, and T=4 achieved AP 0.0035/0.0579/0.2847, recall
0.0253/0.2341/0.7262, R20 0.0088/0.0821/0.4751, and actual FP/image
0.3817/0.3925/0.3792. The ANN operating point exceeded the holdout budget;
its next conservative locked point produced recall 0.8084 and R20 0.5660 at
0.3525 FP/image, still above T=4 accuracy.

ANN/T1/T2/T4 head latency was 7.68/15.95/18.36/22.25 ms/image; end-to-end
latency was 445.49/453.76/456.17/460.06 ms/image. Peak run-level MPS driver
memory was 2.31 GiB. Overall weighted spike activity was 0.000227/0.004205/
0.013915 for T=1/2/4, but dense MPS executes every timestep, so this is not an
energy measurement. Decision: **NO-GO**. See
`docs/reports/dinov3_mvr_ann2snn_v2_preparation_2026-10-26.md`.

## 2026-10-27 — Full-MVR Hard/Visibility Sampling Completed (NO-GO)

Completed both matched 20-epoch train5000 sampling arms and the
calibration200-locked holdout1200 comparison. The focused suite passed 25/25
tests. Both runs completed 100,000 optimizer steps with finite losses; the
visibility and hard arms took 8,368.0 and 8,441.4 seconds, respectively, with
1.09 GiB peak reported MPS driver memory.

At calibration-selected thresholds, the uniform baseline achieved AP 0.3727,
AR@100 0.4897, recall 0.8446, R20 0.6334, and 0.4550 actual FP/image. The
visibility arm achieved 0.3474/0.4700/0.8207/0.6334 at 0.3450 FP/image; the
hard arm achieved 0.3612/0.4831/0.8303/0.5894 at 0.3892 FP/image. The baseline
lock exceeded the nominal 0.425 holdout budget, but neither new arm improved
recall or R20 despite satisfying it. Visibility sampling recovered/lost 61/96
baseline GT (33/33 at visibility 20); hard sampling recovered/lost 59/80
(27/42 at visibility 20).

Visibility exposure increased as designed, but weighted replacement reduced
mean unique images per epoch to 3,068.1. Hard-example scores were generated
strictly from complete train5000 predictions, yet difficult-negative terms
were present for 4,994/5,000 images, limiting discrimination. Decisions:
**visibility NO-GO** and **hard mining NO-GO**. See
`docs/reports/dinov3_mvr_hard_visibility_sampling_preparation_2026-10-26.md`
and canonical outputs under
`$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/sampling/evaluation_calibration200_holdout1200_20261026/`.

## 2026-10-27 — Full-MVR Occlusion Augmentation Train1000 Pilot

Implemented deterministic train-only RGB occlusion before frozen DINOv3
feature extraction. The two independent arms share target selection and box
geometry: controlled median-color masking versus irregular train-forest donor
patches filtered by a fixed green-content heuristic. Only visibility-70/100
people are augmented, preserving the limited real evidence in visibility-20/40
examples. Focused augmentation/MVR/evaluation tests passed 25/25, and both
eight-image optimizer smokes produced finite losses and valid checkpoints.

The full train5000 plan was bounded by storage: one cache is about 43 GiB and
only 57 GiB was free. The incomplete current-task cache was stopped at 600
images and moved to Trash. The completed matched pilot instead used the
existing nested train1000 baseline and trained each augmented arm for 20
epochs. Both arms augmented the same 501 annotations in 384 images.

At calibration200-locked operating points on holdout1200, baseline achieved AP
0.2716, AP75 0.1123, AR@100 0.4012, recall 0.7290, R20 0.3812, R40 0.6576,
and 0.3558 FP/image. Controlled masking achieved 0.2657/0.1387/0.4060/0.7221/
0.4692/0.6212 at 0.3283 FP/image: **NO-GO** because R40/R70/AP and net recall
declined. Vegetation achieved 0.2805/0.1342/0.4025/0.7399/0.4399/0.6727 at
0.3750 FP/image: **GO for confirmation**, with +20 visibility-20 and +5
visibility-40 net detections but small losses at visibility 70/100.

See `docs/reports/dinov3_mvr_occlusion_augmentation_pilot_2026-10-27.md` and
`$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/occlusion_augmentation/`.

## 2026-10-28 — Vegetation Occlusion Confirmation Completed (NO-GO)

Completed the matched three-seed train1000 confirmation and evaluated every
checkpoint with calibration200-selected thresholds on a new 216-image,
586-GT test containing the only two validation scenes disjoint from train1000,
val600, calibration200, and holdout1200. The new set has visibility counts
20/40/70/100 = 186/38/167/195. The old, repeatedly inspected holdout1200 was
retained only as a secondary benchmark.

On the fresh test, mean vegetation-minus-control deltas across seeds were AP
+0.0094, AP75 +0.0057, AR@100 -0.0001, recall +0.0097, R20 +0.0717, R40
-0.0263, R70 -0.0100, and R100 -0.0256. Recall's paired image-bootstrap 95%
interval was [-0.0046, +0.0245]. Although the pooled R20 interval was positive,
seed 20261014 regressed in recall (-0.0375) and R20 (-0.0215), and only two
test scenes were available. On secondary holdout1200, mean AP/AR/recall deltas
were -0.0072/-0.0145/-0.0084 and R20 was only +0.0098 with a confidence
interval crossing zero.

The augmentation is therefore **NO-GO for train5000 scaling**: its low-
visibility gain is seed- and scene-dependent, R40 and clearer-person recall
decline, and overall quality does not improve reproducibly. See
`docs/reports/dinov3_mvr_vegetation_augmentation_confirmation_2026-10-28.md`.

## 2026-10-28 — ForestPersons Paper Alignment and MVR Localization Audit

Completed an analysis-only audit using identical val600 GT and saved YOLO11s,
Frozen Full-MVR, and LoRA Full-MVR predictions. The ForestPersons paper uses the
full official train/val/test splits and COCO AP/AR over IoU 0.50:0.95; its DINO
entry is the DETR-family DINO detector, not the DINOv3 backbone. The selected
train5000/val600 project results are therefore pilot results, not a paper
benchmark reproduction.

Localization is the dominant measured MVR limitation. Frozen/LoRA MVR have
704/702 of 749 GT with a saved candidate at IoU>=0.50, close to YOLO's 713,
but only 323/340 reach IoU>=0.75 versus YOLO's 501. Median center error is
0.056/0.057 GT diagonals versus 0.034, while score/IoU Spearman correlation is
0.205/0.209 versus 0.667. No coordinate, anisotropic-scaling, assignment, or
matching bug was confirmed; 26 focused tests passed.

The single recommended next experiment is a matched two-epoch train5000
cached-feature continuation comparing the existing shared FCOS tower with
separate classification and regression/centerness towers initialized by cloning
the trained shared weights. See
`docs/reports/dinov3_mvr_paper_alignment_localization_audit_2026-10-28.md` and
canonical outputs under
`$LOGXY_ARTIFACT_ROOT/outputs/error_analysis/dinov3_mvr_paper_alignment_localization_20261028_rerun1/`.

## 2026-10-28 — Full-MVR Decoupled FCOS Two-Epoch Pilot (NO-GO)

Implemented an optional decoupled FCOS mode while preserving the historical
shared-head state dict and behavior. Classification retains the existing tower;
box regression and centerness use a separately trainable tower initialized as
an exact clone. The shared and decoupled heads have 923,622 and 1,385,702
trainable parameters, respectively.

Both matched train5000 continuations started from the same existing 20-epoch
Frozen Full-MVR checkpoint and completed two epochs/10,000 optimizer steps with
identical data exposure and finite losses. Shared/decoupled runtime was
822.7/892.2 seconds and peak MPS driver memory was 1.099 GiB for both. Focused
architecture, gradient, checkpoint, decoding, and evaluation tests passed 27/27.

On val600, shared versus decoupled AP/AP50/AP75/AR@100 was
0.3427/0.7842/0.2254/0.4810 versus 0.3535/0.8085/0.2356/0.4776. IoU>=0.75
candidate coverage changed only 316 to 319, while score/IoU correlation improved
0.196 to 0.229. At calibration200's nominal 0.425 target, recall/R20/R40 was
0.8251/0.6034/0.7941 for shared and 0.8558/0.6494/0.8471 for decoupled, but
actual FP/image was 0.4233 versus 0.4900. Compared with the original source
checkpoint, decoupled AP/AP75 was effectively flat and AR@100 decreased.

Decision: **NO-GO for a 20-epoch decoupled comparison**. The pilot improved
ranking and recall relative to the continued control but did not provide the
required localization/AR gain or preserve the transferred FP budget. See
`docs/reports/dinov3_mvr_decoupled_fcos_pilot_2026-10-28.md` and outputs under
`$LOGXY_ARTIFACT_ROOT/outputs/dinov3_mvr/decoupled_fcos_pilot/`.

## 2026-10-28 — Full-MVR FCOS Regression-Loss Audit

Verified that the active Full-MVR box objective is mean Smooth L1 on
`log1p(softplus(raw_ltrb))` versus `log1p(target_ltrb)`, weighted by 2.0, with no
IoU term, centerness weighting, or per-GT balancing. All train5000 GT receive
positive supervision, but visibility-20 GT have fewer positive cells on average.

Saved val600 diagnostics show only 323/749 GT have a post-NMS candidate at
IoU>=0.75. Of 45 IoU<0.50 localization failures, 43 involve scale mismatch under
fixed diagnostic rules, and 37 are visibility 20/40. Synthetic autograd checks
confirmed that the current log-distance objective substantially attenuates raw
box gradients for large and very short target distances. The loss is therefore a
credible contributor to AP75 weakness, though not a proven sole cause.

The single recommended next experiment is a matched two-epoch train5000 control
versus gradient-scale-matched **pure GIoU replacement**. This avoids repeating
the previous ineffective additive-GIoU lambda=1 pilot. No training was run.
Focused tests passed 25/25. See
`docs/reports/dinov3_mvr_fcos_regression_loss_audit_2026-10-28.md` and outputs
under `$LOGXY_ARTIFACT_ROOT/outputs/error_analysis/mvr_fcos_regression_loss_audit_20261028/`.

## 2026-10-28 — Full-MVR Pure-GIoU Two-Epoch Pilot (NO-GO)

Added an optional pure-GIoU regression objective while preserving historical
SmoothL1 behavior. The GIoU coefficient was fixed before training by matching
the final box predictor's initial gradient norm on 64 deterministic train5000
samples (resolved weight 0.419115). Reused the verified identical shared
SmoothL1 continuation and trained only the matched GIoU arm for two epochs.

On val600, SmoothL1/GIoU AP, AP75, and AR@100 were 0.3427/0.3487,
0.2254/0.2386, and 0.4810/0.4822. IoU>=0.75 candidate coverage increased only
316 to 322; score-IoU correlation fell 0.1960 to 0.1923 and scale-outlier boxes
increased 162 to 164. The calibration200-locked 0.425 operating point yielded
GIoU recall/R20/R40 0.8398/0.6494/0.8000 but overshot to 0.4633 FP/image.
An explicitly exploratory val600-matched diagnostic at <=0.425 FP/image gave
0.8331/0.6494/0.7824 versus control 0.8251/0.6034/0.7941.

Decision: **NO-GO for 20 epochs**. AP75 and high-IoU coverage gains missed the
predeclared thresholds, calibration did not preserve the FP budget, R40 declined
at matched FP, and measured scale errors did not improve. Training took 878.9 s
with 1.107 GiB peak MPS memory; 35 focused tests passed. See
`docs/reports/dinov3_mvr_fcos_giou_loss_pilot_2026-10-28.md`.

## 2026-10-28 — Full-MVR FCOS Positive-Assignment Audit

Completed a geometry-only audit of production stride-16 assignment using
corrected image-ID lookup, train5000 annotations, cached preprocessing geometry,
and existing val600 localization diagnostics. The corrected current counts are
6,415 GT and 50,525 positives; the older 6,431 figure came from pre-fix filename
resolution. The assignment uses inside-box 1.5-stride center sampling,
smallest-area overlap ownership, and nearest-center fallback.

No dominant assignment bug was found. Only 7/6,415 train GT use geometrically
imperfect fallback targets, 204/50,525 cells are contested, and one GT loses all
final ownership. Val600 has no fallback, contested, or zero-positive GT. However,
visibility-20 GT receive 7.08 positives on average versus 8.26 for visibility
100, while 1-2-stride objects receive only 2.34. On val600, positive count has
Spearman 0.216 with best candidate IoU; IoU>=0.75 rates rise from 19.5% at 2-4
positives to 47.0% at >=9, though size and visibility confound this relationship.

Assignment is therefore a secondary supervision imbalance, not the dominant
localization cause. The one bounded follow-up is regression-only top-4
center-nearest positive selection while preserving classification assignment.
A geometry projection halves regression locations and largely equalizes
visibility exposure; no training was run. Predeclared GO criteria require
+0.015 AP75, +0.02 IoU75 coverage, preserved AR/R20/R40, actual FP/image
<=0.425, and no new zero-supervision GT. Thirty focused tests passed. See
`docs/reports/dinov3_mvr_fcos_positive_assignment_audit_2026-10-28.md`.

## 2026-10-29 — Full-MVR FCOS CIoU Loss Ablation Completed (NO-GO)

Reconciled the regression-loss request with the completed pure-GIoU and
decoupled-tower NO-GO pilots. GIoU is already implemented and tested; DIoU is
less aligned with the measured failures because only 2/45 strict localization
failures are center-dominant, while 43/45 involve scale error. Prepared pure
CIoU as the single new candidate because it adds both normalized center and
aspect-ratio penalties.

Added an optional `ciou` regression mode with deterministic training-only
gradient-scale matching. Historical `smooth_l1_log` remains the unchanged
default. Tests cover geometry, aspect and center penalties, degenerate boxes,
finite gradients, zero positives, backward compatibility, and deterministic
gradient measurement; 23 focused tests passed.

Executed the one approved two-epoch CIoU train5000 arm and the
calibration200-locked val600 comparison. Smooth L1 versus CIoU: AP
0.3427/0.3365, AP75 0.2254/0.2186, AR@100 0.4810/0.4738, IoU>=0.75 coverage
316/311, and score-IoU Spearman 0.1960/0.2028. At calibration-selected
thresholds, recall was 0.8251/0.8318, R20 0.6034/0.6264, R40 0.7941/0.8000,
but actual FP/image was 0.4233/0.4967. CIoU therefore regressed all primary
localization metrics and exceeded the FP budget: **NO-GO for 20 epochs**. See
`docs/reports/dinov3_mvr_fcos_ciou_loss_preparation_2026-10-29.md`.

## 2026-10-29 — Regression-Only Central-Top4 Assignment Pilot Completed (NO-GO)

Implemented the single minimal experiment supported by the completed FCOS
assignment audit. Classification assignment, smallest-area ownership, fallback
targets, Smooth L1, centerness targets, architecture, and inference remain
unchanged. An opt-in `central_topk` mode restricts only box and centerness loss
to at most four final-owned cells nearest each GT center; historical `all`
assignment remains the default.

Focused correctness, ownership, fallback, gradient, compatibility, and CLI
tests pass (**23 passed**). The matched two-epoch train5000 arm completed with
50,525 classification positives and 25,010 regression/centerness positives per
epoch. All-cell versus central-top4 val600 results were AP75 0.2254/0.2012,
AR@100 0.4810/0.4650, IoU>=0.75 coverage 316/298, recall 0.8251/0.7837, R20
0.6034/0.5690, R40 0.7941/0.7235, and calibration-locked FP/image
0.4233/0.4567. Central top-4 is **NO-GO**; retain production all-cell
assignment. See
`docs/reports/dinov3_mvr_fcos_central_top4_preparation_2026-10-29.md`.

## 2026-10-29 — Full-MVR Quality-Aware Centerness Pilot Completed (NO-GO)

Audited saved Full-MVR raw candidates and prior scoring experiments. Score-IoU
alignment is weak (~0.20) and ranking/NMS removes valid boxes, but fixed-box
rescoring, Soft-NMS, and the prior multiplicative train400 IoU-quality branch
did not improve controlled-budget recall. Ranking is therefore a secondary,
not dominant, limitation.

Executed the one distinct minimal test: optionally supervise the existing
centerness output with detached predicted-box IoU while retaining canonical
`sqrt(class*centerness)` inference. This adds no parameters; historical
geometric centerness remains the default. Evaluation now separates raw-box
IoU coverage before filtering from pre-NMS top-300 score-IoU correlation and
postprocessing metrics. The matched arm improved AP/AP75 0.3427/0.2254 to
0.3613/0.2691, AR@100 0.4810 to 0.4874, raw IoU75 coverage 527/749 to
533/749, score-IoU Spearman 0.4095 to 0.4676, recall 0.8251 to 0.8465, R20
0.6034 to 0.6724, and R40 0.7941 to 0.8176. However, calibration-locked
FP/image rose from 0.4233 to 0.4550, violating the 0.425 ceiling. The result
is **NO-GO for further training under the current budget**, despite genuine
ranking gains. See
`docs/reports/dinov3_mvr_fcos_quality_scoring_preparation_2026-10-29.md`.

## 2026-10-29 — Full-MVR Size/Stride/Visibility Localization Audit Completed

Reused the existing val600 per-GT diagnostics and completed stride-8/FPN pilot
reports. Frozen Full-MVR best-candidate IoU is 0.7132, with IoU>=0.75 coverage
323/749; visibility-20 coverage is 41/174 versus 126/212 at visibility 100.
Among 45 strict IoU<0.50 failures, 43 involve scale error and 37 are visibility
20/40. The matched control's raw coverage is 734/749 at IoU>=0.50 and 527/749
at IoU>=0.75, falling post-top-k/NMS to 704/749 and 323/749. Ranking and box
localization both matter.

Existing stride-8 and FPN pilots are NO-GO: stride-8 AP75/AR100/R20 were
0.0576/0.3943/0.4598, while FPN produced 0.1622/0.4579/0.6149. Another
multiscale experiment is not justified. The only recommended follow-up is a
resolution-only short-side-1008 train400 feasibility pilot with the unchanged
stride-16 head. See
`docs/reports/dinov3_mvr_localization_size_stride_visibility_audit_2026-10-29.md`.

## 2026-10-30 — Short-Side 1008 Resolution Pilot Completed (NO-GO)

Ran matched two-epoch train400 Frozen Full-MVR FCOS pilots at short sides 672
and 1008 using the same source checkpoint, seed, optimizer, Smooth L1 loss,
all-cell assignment and calibration200/val600 protocol. The 1008 arm reduced
AP/AP75 0.3631/0.2656 to 0.2761/0.1346, AR@100 0.4834 to 0.4308, raw IoU75
coverage 534/749 to 503/749, post-NMS IoU75 coverage 334/749 to 240/749, and
valid-budget R20 0.6207 to 0.4655. Both arms were finite; peak cached-head
MPS memory was approximately 1.10 GiB. 1008 feature extraction required about
95 minutes across train/calibration/val caches. Resolution-only scaling is
**NO-GO** for train5000; see
`docs/reports/dinov3_mvr_resolution1008_train400_pilot_2026-10-30.md`.

## 2026-10-30 — Detector Consolidation and Data-Scaling Audit

Consolidated the strongest verified YOLO11s, Frozen Full-MVR and LoRA-MVR
artifacts and audited scaling beyond train5000. On the selected val600 pilot,
YOLO11s remains strongest (AP 0.5541, AP75 0.5687, AR@100 0.6339, recall
0.9039, R20 0.7701); Frozen Full-MVR reports AP 0.3623/AP75 0.2675/AR@100
0.4900 and LoRA-MVR AP 0.3652/AP75 0.2722/AR@100 0.4873 under different
continuation protocols. Published full-split ForestPersons numbers are not
directly comparable to these train5000/val600 pilots. The four-nearest-cell
central-top4 pilot was already completed NO-GO, so data scaling is the one
remaining justified direction.

The post-cleanup local inventory has 7,216 images: all train5000 and retained
validation subsets, but 89,076 images from the official all-image manifest are
absent. Current free disk is about 82 GiB. Estimated Full-MVR storage is about
86 GiB for 10k and 172 GiB for 20k, before safety margin; fixed-20-epoch head
training is roughly 4.5 h and 9 h respectively. A scene/sequence-audited
train10k, short-side-672 experiment is recommended only after obtaining 5,000
additional official train images and storage. GO requires AP75 +0.03, AR@100
+0.02, R20 +0.03, R40 loss <=0.02, FP/image <=0.425 and independent
confirmation. See
`docs/reports/dinov3_data_scaling_vs_assignment_audit_2026-10-30.md`.

## 2026-10-30 — Cross-Dataset and Above-Canopy Audit

Consolidated the completed Weitefeld, SARD and AOS studies without rerunning
inference or downloading data. SARD is the strongest usable above-canopy RGB
transfer benchmark: DINOv3 LoRA FCOS reached recall 0.1311 and AR@100 0.1000
on mountain200, versus YOLO recall 0.0787 and AR@100 0.0482. Weitefeld labels
remain unsuitable for confirmed-person recall. AOS raw-view geometry is
blocked by missing DEM/virtual-camera/3D-contour files; only integral-image
evaluation is currently valid. DINO-WM is deferred because local datasets lack
verified tracks and temporal/action supervision. See
`docs/reports/cross_dataset_above_canopy_audit_2026-10-30.md`.

## 2026-10-31 — AOS Geometry Feasibility Recheck

Rechecked the downloaded AOS Stage 1 files, inventories and F8 geometry
artifacts. Poses, COLMAP reconstructions, calibration, rectification and KML
tracks are present, but no DEM/terrain surface, exact virtual-camera
configuration, focal-surface parameters or original 3D person contours were
found. Raw-view reprojection remains **BLOCKED**. Official RGB/thermal
integral-image evaluation remains **READY** within its own coordinate frame.
The next experiment is geometry-only reprojection after obtaining the missing
author metadata; no detector training precedes it. See
`docs/reports/aos_geometry_feasibility_recheck_2026-10-31.md`.

## 2026-10-31 — AOS Canonical Integral-Image Pilot Completed

Ran a bounded frozen zero-shot comparison on all 18 unique canonical AOS
integral products (7 TRAIN, 1 VALID, 10 TEST; 99 people). YOLO11s achieved
recall 0.0606, AP 0.0128, AP50 0.0380, AP75 0.0014 and AR@100 0.0616 at
FP/image 1.6111. DINOv3 LoRA FCOS achieved recall 0.0303, AP 0.0063, AP50
0.0334, AP75 0.0002 and AR@100 0.0444 at FP/image 1.5000. The DINO TEST-only
subset exactly reproduces the prior 10-image result. Augmented focal-plane
variants were excluded because they are overlapping renderings, not
independent samples. See
`docs/reports/aos_integral_canonical18_pilot_2026-10-31.md`.

## 2026-10-31 — Anomaly-Detection Complementarity Reassessment

Audited the completed DINOv3 patch-kNN and RX artifacts and the blocked
EfficientAD feasibility result. Patch-kNN remains a patch-level diagnostic
(AUROC 0.8037, AP 0.1338); RX is weaker (AUROC 0.5787, AP 0.0314). Neither
saved output contains machine-readable anomaly boxes or per-patch score arrays,
so valid complementarity at FP/image 0.425 or visibility 20/40 cannot be
computed without a new proposalization step. EfficientAD remains blocked by
the lack of reliable normal-only training images. See
`docs/reports/anomaly_detection_complementarity_reassessment_2026-10-31.md`.

## 2026-10-31 — Offline Patch-kNN Proposalization Pilot

Reconstructed patch-kNN anomaly maps from existing cached DINOv3 features and the
5,000-patch background bank, without backbone inference. An 8-connected component
proposalizer with calibration200-only threshold selection produced 6/1461
holdout1200 matches at 0.2342 FP/image. Adding these proposals to the locked
LoRA-MVR detector at its 0.59 operating point recovered no additional people and
increased FP/image from 0.3933 to 0.6233. This is **NO-GO** for offline anomaly
proposalization. See
`docs/reports/dinov3_patch_knn_proposalization_pilot_2026-10-31.md`.

## 2026-10-31 — RX/EfficientAD Workplan Review

Reviewed Davide's local internship brief and all anomaly artifacts. RX is the
only completed classical anomaly baseline: RGB patch mean/std, AUROC 0.5787 and
patch AP 0.0314 on val600, with saved model/background/heatmap artifacts. The
DINOv3 patch-kNN result remains a stronger patch diagnostic (AUROC 0.8037/AP
0.1338), while its offline proposalization was separately NO-GO. EfficientAD
has not been trained: train5000 has zero annotation-free images and the official
train split has only 13, which is not a defensible normal-only corpus. A
masked-background EfficientAD adaptation is **PREPARED** as the single possible
next anomaly experiment, not a standard EfficientAD baseline. See
`docs/reports/anomaly_detection_workplan_review_2026-10-31.md`.

## 2026-10-31 — Masked-background EfficientAD Pilot Preparation

Prepared, but did not execute, a bounded EfficientAD-style masked-background
adaptation. The protocol uses 300 train5000 images, excludes annotated persons
with a 32px resized safety margin, and reserves a train-derived calibration
split; val600 remains locked. This is not standard normal-image EfficientAD and
retains contamination risk from unlabeled or heavily occluded people. Anomalib,
Lightning and EfficientAD weights are unavailable locally, so supervisor
approval and a separate environment are required. See
`docs/reports/efficientad_masked_background_preparation_2026-10-31.md`.

Final readiness audit verified that all local environments use torch 2.9.0 and
lack Anomalib, Lightning and EfficientAD teacher weights. Current Anomalib's
CPU extra requires torch >=2.10/torchvision >=0.25, so the pilot must use a new
isolated environment. The official EfficientAD-S defaults and teacher archive
requirements were recorded; no installation or download was performed. The
next authorized action is only a 10-step FP32 MPS/CPU smoke test after approval.

## 2026-11-02 — Full-MVR Box-Scale Calibration Pilot

The existing predicted-IoU-centerness checkpoint did not beat its control on
calibration200, so no new holdout inference was justified for that checkpoint.
Instead, a calibration-only center-preserving global box correction was tested:
width x1.0424 and height x0.9981, estimated from 235 calibration matches. On
holdout1200 it improved AP 0.3628→0.3695, AP75 0.2741→0.2767 and AR@100
0.4823→0.4880. At the valid calibration-0.35 operating point, recall stayed
0.8371 and FP/image stayed 0.3750; R40 improved 0.7758→0.7909 while R20 fell
0.6305→0.6158. Decision: **narrow GO** as optional localization calibration,
not a default low-visibility improvement. See
`docs/reports/dinov3_mvr_box_scale_calibration_pilot_2026-11-02.md`.

## 2026-11-02 — Independent Box-Scale Validation

Evaluated the already-fixed width/height correction (1.0424/0.9981) without
retuning on the 216-image, two-scene split that has zero image/filename/scene
overlap with train5000, calibration200, holdout1200 and val600. On the original
Frozen Full-MVR train5000 checkpoint, baseline/corrected AP was 0.4360/0.4299,
AP75 0.3354/0.3272, AR@100 0.5391/0.5326 and post-NMS IoU>=0.75 coverage
311/307 of 586. At the fixed 0.59 threshold, recall was 0.8823/0.8840, R20 and
R40 were unchanged, and FP/image was 0.4861/0.4815; both exceeded the 0.425
ceiling. Only two scene clusters prevent a defensible scene-bootstrap CI.
Decision: **NO-GO** for adoption; retain the correction as optional historical
code only. See
`docs/reports/dinov3_mvr_box_scale_independent_validation_2026-11-02.md`.

## 2026-11-02 — Final ForestPersons Detector Benchmark Consolidation

Consolidated existing YOLO11s, Frozen Full-MVR and LoRA Full-MVR predictions
without inference on the common 1,200-image/1,461-GT exact-image-disjoint
holdout. The split is not scene-disjoint and has been inspected previously.
At existing calibration-only compliant operating points, YOLO/Frozen/LoRA
recall was 0.9062/0.8371/0.8392, R20 0.7859/0.6305/0.6452 and FP/image
0.3367/0.3750/0.3933. AP75 was 0.6247/0.2741/0.2657 and saved-candidate
IoU>=0.75 coverage 1012/657/648 of 1,461, confirming high-IoU localization as
the largest DINOv3 gap. LoRA had 52 GT detections missed by YOLO, but YOLO had
150 missed by LoRA. The next recommended direction is a predeclared multi-seed
longer LoRA-MVR adaptation study with scene-grouped evaluation, not another
completed localization variant. See
`docs/reports/forestpersons_final_detector_benchmark_2026-11-02.md`.

## 2026-11-02 — Longer LoRA Full-MVR Adaptation Audit

Audited every relevant Frozen/LoRA run, checkpoint and training history. No
Full-MVR LoRA experiment exceeds the completed two-epoch, one-seed continuation;
the 20-epoch MVR runs trained frozen-backbone heads. The existing adapters did
genuinely update all 48 q/v LoRA tensors, but their val600 AP75 gain did not
transfer to holdout1200: Frozen/LoRA AP75 was 0.2741/0.2657 and IoU>=0.75
coverage 657/648, while LoRA's AP and recall gains were only +0.0032/+0.0021.
Long 20-epoch LoRA training is therefore not justified. A bounded four-epoch,
three-seed matched replication is **PREPARED** as a hypothesis-closing study,
with calibration200-only threshold locking, scene-grouped val600 analysis and
one-time scene216 secondary evaluation. Estimated sequential cost is about
35 hours and 11.9-12.5 GiB peak MPS memory. See
`docs/reports/dinov3_mvr_longer_lora_adaptation_audit_2026-11-02.md`.

## 2026-11-02 — Full-MVR FCOS DFL Feasibility Audit

Verified that DFL has only been executed in the separate YOLO-style head, not
in canonical shared MVR-FCOS. Reproducing the active train5000 stride-16 target
assignment yielded 50,525 positive cells and 202,100 L/T/R/B side targets.
Distances have median 2.648, P99 12.233 and maximum 30.461 stride units. A
16-point `0..15` distribution would clip at least one side in 423 positive cells
(0.84%), concentrated at visibility 40 (1.98%); no target exceeds 32. The
recommended minimal design is therefore pure DFL with support `0..32`, no IoU
term, unchanged classification/centerness/assignment, and matched deterministic
regression-predictor reset in both arms. One cached-feature two-epoch pilot is
**GO for implementation but remains unexecuted**; estimated cost is 28-32
minutes total and below 1.3 GiB peak MPS memory. See
`docs/reports/dinov3_mvr_fcos_dfl_feasibility_2026-11-02.md`.

## 2026-11-02 — Full-MVR FCOS Pure-DFL Pilot

Implemented and completed the matched cached-feature two-epoch train5000
comparison with reset regression predictors. Pure DFL (`reg_max=32`) was
**NO-GO**: val600 AP/AP75/AR@100 changed from 0.3527/0.2724/0.4830 to
0.3386/0.2269/0.4790, and post-NMS IoU>=0.75 coverage fell from 341/749 to
315/749. The calibration-0.425 thresholds transferred to 0.440/0.505 FP/image,
so neither met the strict ceiling; DFL was worse. It also clipped gradients on
3,565 and 2,970 steps per epoch versus 35 and 12 for control, despite finite
losses, zero out-of-range targets and no MPS OOM. Do not scale or combine this
DFL configuration. See
`docs/reports/dinov3_mvr_fcos_dfl_pilot_2026-11-02.md`.

## 2026-11-02 — Deformable FCOS Regression Feasibility

Verified that no deformable-convolution regression head has been tested in the
DINOv3 Full-MVR FCOS pipeline; the historical Deformable Faster R-CNN workflow
is CUDA/MMDetection preparation only. A synthetic torchvision deformable
convolution forward/backward succeeded on CPU but failed on Apple MPS because
`torchvision::_deform_conv2d_backward` is not implemented in PyTorch 2.9.0 /
torchvision 0.24.0. CPU fallback was not accepted as a substitute. The minimal
box-only adaptive-sampling pilot is therefore **BLOCKED** and no model code or
training output was created. See
`docs/reports/dinov3_mvr_fcos_deformable_regression_feasibility_2026-11-02.md`.

## 2026-11-02 — Frozen Full-MVR DETR-Head Feasibility

Verified that the cancelled custom DINOv3-DETR work never produced a checkpoint
or result; MMDetection DETR/Deformable R-CNN remain CUDA setup-only, while the
completed DEIMv2-S result uses a distilled ViT-Tiny and is not a matched head
comparison. A minimal non-deformable three-layer, 100-query PyTorch decoder was
tested synthetically at the largest cached grid (3,738 tokens): native MPS
forward/backward and AdamW succeeded with finite nonzero gradients and no
custom CUDA or CPU-fallback operator. The proposed controlled study freezes the
existing trained Full-MVR readout, trains fresh matched FCOS and DETR heads for
20 epochs on train5000, selects thresholds on calibration200 and evaluates on
val600. Status is **GO FOR IMPLEMENTATION, NOT EXECUTED**; estimated sequential
cost is 5-8 hours. See
`docs/reports/dinov3_mvr_detr_head_feasibility_2026-11-02.md`.

## 2026-11-03 — Frozen Full-MVR DETR-Head Bounded Pilot

Implemented the native-PyTorch three-layer, 100-query DETR head and completed
matched four-epoch train5000 runs against a freshly initialized canonical FCOS
head. Both arms froze the identical trained Full-MVR readout and reused cached
blocks 3/6/9/12. Seven focused tests and real MPS smokes passed. On the
calibration200-locked val600 evaluation, FCOS/DETR AP was 0.3311/0.0019, AP75
0.2146/0.0002, AR@100 0.4561/0.1332, recall 0.8224/0.0093, R20
0.6092/0.0057, R40 0.7765/0.0000 and candidate IoU>=0.75 coverage
0.3912/0.0668. Actual FP/image was 0.4300/0.3867; FCOS therefore narrowly
overshot the locked 0.425 val600 budget. DETR losses decreased throughout, but
all 20,000 steps were gradient-clipped. Status is **NO-GO for automatic
20-epoch scaling**; slow DETR convergence is acknowledged, but the bounded run
missed every predeclared continuation criterion. See
`docs/reports/dinov3_mvr_detr_head_pilot_2026-11-03.md`.

## 2026-11-03 — Web-versus-Satellite DINOv3 Checkpoint Audit

Reconciled Davide's web-versus-satellite workplan item with all completed
ViT-L experiments and the current local model cache. Meta still provides no
SAT-493M ViT-S/16, so swapping satellite weights into the existing ViT-S
Full-MVR detector remains **BLOCKED**. Both official architecture-matched
ViT-L/16 weights are already local and complete: web/satellite safetensors are
each 1,212,559,808 bytes with verified SHA-256 hashes, width 1024, 24 blocks,
16 heads, patch 16 and four register tokens. Their official normalization
differs and must be preserved. The matched short-336 train400 LoRA+FCOS pilot
is already complete and must not be repeated; web AP/AP75/AR@100 was
0.1409/0.0332/0.2987 versus satellite 0.0656/0.0085/0.2435. If stronger
evidence is required, the recommended single next experiment is a frozen
final-layer ViT-L/16 + fresh FCOS train5000 comparison at short336, using
calibration200-only threshold selection. It is **READY IN PRINCIPLE, NOT
EXECUTED**; estimated cost is 5-7 hours and 20-25 GB, while four-layer ViT-L
MVR caching is not storage-efficient on the current 84 GiB free disk. See
`docs/reports/dinov3_web_satellite_checkpoint_audit_2026-11-03.md`.

## 2026-11-03 — Detector-Baseline Phase Closure Audit

Consolidated every detector baseline requested in Davide's workplan. The local
YOLO11s train5000 benchmark is complete and remains strongest. Official
DEIMv2-S zero-shot is the only working local DETR-family reference; its val600
AP/AP75/AR@100 is 0.3408/0.3544/0.6016, but recall/R20 is only
0.5033/0.1782 because it has no ForestPersons training. The bounded custom
Full-MVR DETR head is a completed negative experiment, not a reproduction of
published DETR. Published DETR R50, detrex-DINO and Deformable R-CNN remain
literature/CUDA preparations only: no local ForestPersons checkpoint exists,
and DCN/MMCV operators are not faithfully supported on MPS. DEIMv2-S train400
is technically prepared but remains gated by its non-commercial license and
supervisor authorization. No additional executable baseline is important
enough to delay Fusion. Status: **LOCAL DETECTOR-BASELINE PHASE CLOSED;
CUDA-FAITHFUL REPRODUCTIONS DEFERRED**. See
`docs/reports/detector_baseline_closure_audit_2026-11-03.md`.

## 2026-11-03 — Fusion Dataset Readiness Audit

Verified that neither WiSARD nor RGBTDronePerson is locally available: no
images, annotations, pair manifests, metadata, archives, or dataset-specific
reports were found under the project and data roots. Their pairing,
co-registration, annotation coordinates, independent splits, and licenses
therefore remain **BLOCKED**, not assumed. AOS remains the only verified local
paired RGB--thermal source: its 9,612 RGB/9,612 thermal integral products have
exact pairing, shared 512x512 coordinates, byte-identical labels, and official
scene-disjoint splits, but the completed experiments favored thermal-only and
should not be repeated. AOS raw views remain blocked by missing terrain,
virtual-camera, and 3D-contour metadata; Weitefeld lacks confirmed-person truth;
SARD is RGB-only. The prioritized next action is supervisor-approved official
WiSARD acquisition followed by a read-only pairing/license/split audit before
any Fusion implementation. See
`docs/reports/fusion_dataset_readiness_audit_2026-11-03.md`.

## 2026-11-03 — Phases 1-3 Handoff to Fusion

Consolidated the completed dataset, detector, DINOv3 head/MVR/LoRA,
localization, anomaly, efficiency, and web-versus-satellite work without new
training or inference. On the matched holdout1200, YOLO11s remains strongest
(AP/AP75/recall 0.5710/0.6247/0.9062). LoRA Full MVR is the strongest DINOv3
arm by AP/recall (0.3660/0.8392), while Frozen Full MVR retains slightly better
AP75 (0.2741 versus 0.2657), confirming that longer localization research has
not closed the YOLO gap. AOS contains 9,612 paired renderings per modality but
only 18 canonical independent scene products (7 TRAIN/1 VALID/10 TEST, 99
people); completed fusion variants did not beat thermal-only. Meaningful new
Fusion evidence therefore requires approved WiSARD/RGBTDronePerson access or
the missing AOS raw-view geometry. The prioritized experiment is a simple
scene-disjoint WiSARD RGB/thermal/mean-fusion comparison after an ingestion and
license gate. See
`docs/reports/phase1_phase3_handoff_to_fusion_2026-11-03.md`.

## 2026-11-03 — Masked-Background EfficientAD Execution Authorized

The user reported that supervisor Davide approved the masked-background
EfficientAD adaptation, creation of a separate dependency environment, and
download of the official EfficientAD teacher weights. Written approval was not
independently inspected or verified; this entry records user-reported
authorization only. Controlled execution must still pass teacher provenance,
dependency compatibility, and a maximum 10-step FP32 smoke test before the
300-image bounded pilot may run.

Stage 1 subsequently completed in a new isolated Python 3.11 environment with
Anomalib 2.7.0, PyTorch 2.10.0 and torchvision 0.25.0. The official teacher
archive matched Anomalib's published SHA-256, the small teacher loaded strictly,
and a teacher-only MPS forward was finite. Execution stopped before the
training smoke because the official loss unconditionally requires the separate
1,557,161,267-byte ImageNette archive; downloading that auxiliary training
dataset was not included in the recorded approval. No ImageNette data were
downloaded and no official loss was removed or substituted. Status remains
**PREPARED/BLOCKED PENDING EXPLICIT IMAGENETTE AUTHORIZATION**. See the
preparation report and
`outputs/efficientad_masked_background/stage1_environment_20261103/stage1_provenance.json`.

## 2026-11-03 — Masked-Background EfficientAD-S Completed

After explicit user authorization for ImageNette, the official 1,557,161,267
byte archive matched its published SHA-256 and extracted to 9,469 train plus
3,925 validation images. The deterministic ForestPersons protocol produced 240
training and 60 train-derived calibration crops from 300 unique train5000
images; every crop avoided 32px-dilated annotations and all source filenames
were disjoint from calibration200, val600 and holdout1200. These remain
annotation-excluded backgrounds, not verified person-free images.

The 10-step FP32 MPS smoke passed. Official EfficientAD-S teacher/student/AE
losses, including the ImageNette penalty, then completed 4,800 steps (20
epochs) in 1,186.1 s with finite losses/gradients and 1.22 GiB peak observed
MPS driver allocation. On locked val600 using the canonical 16x16 patch labels,
the adaptation reached AUROC **0.6018** and AP **0.0339**. This exceeds RX
(0.5787/0.0314) but remains far below DINOv3 patch-kNN (0.8037/0.1338).
Visibility-20 improved over RX (AUROC/AP 0.5915/0.0057 versus
0.5499/0.0047); visibility-40 was slightly lower (0.5824/0.0069 versus
0.5871/0.0073). Inference was 0.530 s/image with 5.12 GiB peak observed MPS
driver allocation. **GO as completion of the anomaly baseline; NO-GO for
detector integration or scaling.** See
`docs/reports/efficientad_masked_background_results_2026-11-03.md`.

## 2026-11-03 — Phase 4 WiSARD Benchmark Preparation

A fresh local inventory confirms that WiSARD and RGBTDronePerson remain absent.
The official University of Washington WiSARD page provides a 40.54 GB full
Google Drive archive and a 971.6 MB one-flight sample; both currently redirect
to Google sign-in. The full release is required for a scene/flight-disjoint
benchmark. Current 79 GiB free disk is insufficient to safely preserve the
archive, extracted data, and feature caches; at least 100 GiB or external
archive storage is required. The site displays broad MIT-style wording, but it
does not unambiguously state that human-subject imagery/annotations are covered,
so company-internship use must be confirmed with `afsl@uw.edu`.

WiSARD supplies temporally synchronized pairs, normalized one-class person
labels, and folder-level condition YAML, but temporal pairing is not spatial
registration. Its paper explicitly reports poor cross-spectral ORB alignment.
Same-cell mean feature fusion is therefore blocked unless release geometry or a
predeclared registration audit verifies alignment. A concrete acquisition,
integrity, scene-grouped 60/20/20 split, matched RGB/thermal/mean-FCOS protocol,
FP/image <=0.425 evaluation, and GO/NO-GO criteria are documented in
`docs/reports/wisard_phase4_benchmark_preparation_2026-11-03.md`. The official
RGBTDronePerson fallback is publicly linked and explicitly CC BY 4.0, but is
less wilderness-specific. Status: **PREPARED/BLOCKED ON WISARD ACCESS, TERMS,
DISK HEADROOM, AND ALIGNMENT**. No data were downloaded and no model ran.

## 2026-11-03 — Phase 4 RGBTDronePerson Acquisition Gate

The official RGBTDronePerson source, release, and license were verified without
downloading data. The public Google Drive release contains
`RGBTDronePerson.zip` (file ID `18zm2CaJS73a6eUHXUQ6_cjjbrurSkm9C`) at exactly
1,573,829,771 bytes (1.466 GiB). The official page reports 6,125 paired
RGB/thermal images and 70,880 instances and licenses the dataset under CC BY
4.0 with attribution/citation; the separate official code is Apache-2.0.

Current free space is 79 GiB, sufficient for a conservatively estimated 33 GiB
archive/extraction/cache experiment while retaining a 20 GiB reserve. Official
code verifies same-filename `visible/`/`thermal/` pairing, COCO `xywh`
annotations, classes person/rider/crowd, and train/validation JSONs, but does
not establish scene or flight independence. The dataset explicitly contains
cross-modal position shifts, so same-cell feature mean remains conditional on
a measured alignment gate. No download was started because explicit
RGBTDronePerson acquisition authorization is not recorded. Status:
**PREPARED/BLOCKED ON DOWNLOAD AUTHORIZATION**. See
`docs/reports/rgbtdroneperson_phase4_acquisition_gate_2026-11-03.md`.

## 2026-11-04 — Approved SAFE Storage Cleanup Completed

Executed only the finalized, protection-verified SAFE manifest
`outputs/storage_cleanup/storage_audit_20261104/safe_deletion_manifest.jsonl`
(SHA-256
`68cff4445ca348af57e22d8c08119a40b1c94f08816eb827a03e96354bb8d931`).
All 17,674 exact regular-file entries passed hash/count/size/path/symlink checks
and were deleted successfully: 95,579,025,889 logical bytes, with zero skips or
failures. APFS free space increased by 94,082,662,400 bytes (87.62 GiB), and
the Desktop LogXY tree fell from about 121.6 GiB to 34.02 GiB allocated; free
disk is now about 164.83 GiB.

Post-cleanup integrity verification found zero manifest entries remaining,
all REVIEW paths retained, all protected best/reference checkpoints present,
all required annotations and five ForestPersons manifests parseable, 7,216
ForestPersons images present, 13,394 extracted ImageNette images present, and
17 feature-cache summary JSON files retained. No datasets, checkpoints,
predictions, metrics, reports, code, configurations, or Phase 4 dependencies
were removed. See
`docs/reports/logxy_storage_cleanup_audit_2026-11-04.md` and the execution,
deletion, and integrity JSON records under the storage-cleanup output folder.

## 2026-11-04 — RGBTDronePerson Extracted and Validated for Phase 4

The manually downloaded official archive was integrity-tested and extracted
without overwrite into `data/rgbt_dronesperson/extracted_20261104`; the ZIP was
preserved. Its 1,573,829,771-byte size matches the official release and its
local SHA-256 is
`8a52fcfa7d87bbdf70a0c9d1001f8868bf7f6ba73e0ca8b64d80c3cbae470972`.
All **6,125** RGB/thermal pairs decode (4,900 train, 1,225 validation), and the
full thermal-reference COCO files contain the expected **70,880** annotations.

The release has three 630x500 annotation canvases over 640x512 images and one
zero-width train box; these must be handled without changing source labels. No
exact train/validation image duplicates were found, but 53 validation pairs
have a highly correlated train near-neighbor in both modalities, and no
authoritative scene/video IDs exist. The split is image-disjoint but not
verified scene-disjoint.

The 1,013-image modality-specific subset confirms severe spatial shift: human
center displacement is 12.04 px median and 23.31 px p95 natively
(15.80/30.59 px at short-side 672), with median same-coordinate IoU 0.033.
Direct same-cell mean feature fusion is therefore **NO-GO**. A
thermal-reference local-window alignment-tolerant Fusion pilot is **PREPARED,
NOT RUN**; visibility metrics are unavailable. See
`docs/reports/rgbtdroneperson_dataset_validation_2026-11-04.md` and
`outputs/rgbtdroneperson/validation_20261104_rerun1`.

## 2026-11-04 — RGBTDronePerson Full-MVR Fusion Pilot NO-GO

A bounded matched pilot used 400 official-train pairs, 100 disjoint
train-derived calibration pairs, and the 1,172-image validation subset left
after removing the 53 predeclared strong train-near-duplicates. This primary
set remains **not verified scene-disjoint**. Thermal, RGB-to-thermal-reference,
and 5x5 local-window Fusion FCOS heads started from the same ForestPersons
Full-MVR FCOS state and received two identical epochs; the DINOv3 encoder and
trained Full-MVR readout were frozen.

At calibration-selected operating points, thermal achieved AP 0.00053,
AR@100 0.02018, recall 0.00301, and 0.3695 FP/image. Fusion achieved AP
0.00110, AR@100 0.02892, recall 0.00558, and 0.4070 FP/image, recovering 40
GT regions and losing 10. RGB-to-thermal exceeded the locked FP budget at
0.5051. Fusion's +0.00258 recall and +0.00874 AR@100 gains are far below the
predeclared +0.02 recall or +0.015 AP/AR criterion; AP75 was effectively
unchanged. **NO-GO for full 4,900-image scaling.** The stride-16 representation
is poorly matched to validation boxes with approximately 9x14-pixel medians.

Feature preparation took 898.4 s and 8.1 GiB; matched training took 72.6 s
total. See
`docs/reports/rgbtdroneperson_full_mvr_fusion_pilot_2026-11-04.md` and
`outputs/rgbtdroneperson/full_mvr_fusion_pilot_20261104`.

## 2026-11-04 — Frozen Full-MVR RoI Box Refiner Pilot NO-GO

Reused the October 14 lightweight RoIAlign head with the trained Frozen
Full-MVR FCOS detector. DINOv3, Full-MVR and FCOS were frozen; only 99,269 RoI
parameters were trained for two epochs on a deterministic 400-image subset of
train5000. Seven focused RoI tests and a real two-image MPS forward/backward
smoke test passed. Training completed in 765.9 s with 2.44 GB peak MPS driver
memory and no non-finite losses.

Calibration200 selected thresholds 0.575/0.545 for baseline/refined at
0.425/0.420 FP/image. With those thresholds locked, val600 AP improved
0.3327->0.3567, AP75 0.2058->0.2408, AR@100 0.4648->0.4726, recall
0.8371->0.8558 and R20 0.6264->0.6724. However, actual val600 FP/image was
0.490/0.505, above the required 0.425 budget. Post-NMS IoU>=0.75 coverage rose
only 303/749 to 315/749 (+1.60 pp), center error worsened, visibility-20 mean
IoU decreased, and medium-object IoU75 coverage fell. **NO-GO** under the
predeclared joint criteria. Holdout1200 and scene-disjoint216 were not run
because the development gate failed. See
`docs/reports/dinov3_mvr_roi_refiner_pilot_2026-11-04.md`.

## 2026-11-04 — Frozen Full-MVR TOOD-Inspired Head Pilot NO-GO

Implemented a bounded MPS-safe T-Head ablation using shared intermediate FCOS
features, image-conditioned task-specific layer mixing, zero-initialized task
adapters and a regression-feature-to-classification residual. It deliberately
omits deformable sampling and TAL assignment, which are unsupported or overlap
completed NO-GO experiments. Initialization exactly reproduces the source
FCOS outputs. Thirteen focused/new-plus-MVR tests passed, as did matched real
two-image MPS optimizer smoke tests.

A newly run FCOS control and TOOD head each trained for two epochs/800 steps on
the same deterministic 400-image train5000 subset. Control/TOOD used
524,646/576,971 trainable parameters, 398.4/399.8 s and approximately 2.45 GB
peak MPS driver memory. On val600, using calibration200-only thresholds, TOOD
reduced AP 0.3548->0.3297, AP75 0.2345->0.1958, AR@100 0.4824->0.4530,
recall 0.8478->0.8331, R40 0.8176->0.7882, raw IoU75 coverage 524->507 and
post-NMS IoU75 coverage 320->289. R20 rose 0.6437->0.6782, but actual FP/image
worsened 0.435->0.460 and both exceeded 0.425. Score-IoU Spearman fell
0.434->0.389. **NO-GO**; holdout1200 and scene216 remained untouched. See
`docs/reports/dinov3_mvr_tood_inspired_pilot_2026-11-04.md`.

## 2026-11-04 — RTMDet-Inspired Head Pilot SKIPPED as Redundant

Reviewed RTMDet against the completed Full-MVR localization program. RTMDet's
distinct 5x5 depthwise blocks belong to its backbone/neck, which are frozen in
the requested head-only pilot; Full-MVR already performs depthwise fine/coarse
context aggregation. Its shared multi-scale head is inapplicable to the active
single-scale map, while FPN/stride-8, decoupled/task-specific heads, task-
aligned and central assignment, GIoU/CIoU and long-schedule/augmentation
directions have already been tested or are explicitly excluded. Transplanting
a 5x5 convolution into the head would not isolate RTMDet's mechanism.

**SKIP:** no sufficiently distinct, evidence-backed head-only variable remained,
so no implementation, smoke test, training or inference was performed. A
faithful future RTMDet study would require an authorized multi-scale
backbone/neck and dynamic-soft-label experiment rather than another FCOS head
variant. See
`docs/reports/dinov3_mvr_rtmdet_inspired_head_skip_2026-11-04.md`.

## 2026-11-04 — RGBTDronePerson Thermal Tiny-Object Tiling Pilot NO-GO

Diagnosed the Phase 4 resolution bottleneck and ran one bounded thermal-only
2x2 tiled-inference pilot using the existing frozen DINOv3/Full-MVR and trained
thermal FCOS head. Eight focused/new-plus-existing tiling tests and a real MPS
smoke test passed. No weights changed. Calibration100 selected threshold 0.47;
the primary evaluation remained the near-duplicate-filtered val1172 (11,641
GT, not verified scene-disjoint).

Full/tiled AP was 0.000527/0.000284, AP75 0.000089/0.000009, AR@100
0.02018/0.01338, recall 0.00301/0.00163 and FP/image 0.3695/0.3541. Tiling
raised native `<16 px` recall from 9/6819 to 16/6819, but reduced 16-32 px
recall from 26/4784 to 3/4784; it recovered 19 different GT and lost all 35
full-image TPs. Pre-NMS IoU50/75 coverage changed 11.78/0.56% to 11.55/0.50%.
At 0.926 s/image and 1.27 GB peak MPS memory, the added resolution did not
produce a usable aggregate detector. **NO-GO** for tiled scaling and for
resuming Fusion with the current stride-16 representation. See
`docs/reports/rgbtdroneperson_tiny_object_resolution_pilot_2026-11-04.md`.

## 2026-11-04 — RGBTDronePerson Genuine Stride-8 Thermal Branch Pilot GO

Implemented a 616,614-parameter MPS-safe detector that extracts genuine
stride-8 detail directly from thermal pixels and optionally fuses aligned,
frozen Full-MVR stride-16 context. It does not upsample stride-16 features as a
substitute for detail. Thirteen focused/new-plus-existing tests and a real
two-image MPS optimizer smoke passed. CNN-only and CNN+MVR used matched
train400 records, initialization, seed, image order, two epochs and 200 steps;
the exactly matched historical stride-16 thermal control was reused.

On calibration-locked, near-duplicate-filtered val1172, stride-16/CNN-only/
CNN+MVR AP was 0.00053/0.02969/0.04774, AR@100 0.02018/0.14990/0.16948,
recall 0.00301/0.02216/0.03479 and FP/image 0.3695/0.2474/0.2551. CNN+MVR
raised `<16 px` recall from 9/6819 to 149/6819 and `16-32 px` recall from
26/4784 to 256/4784. Pre-NMS IoU50/75 coverage rose from 11.78/0.56% to
68.72/14.66%; post-NMS coverage reached 53.84/5.80%. It recovered 399 baseline
misses and lost 29 baseline matches. Context also clearly beat CNN-only.

Training took 70.7/57.3 s and cached-context evaluation 0.0358/0.0362 s/image;
observed MPS allocation was about 1.15 GB. **GO for the architecture
hypothesis**, not automatic full4900 scaling or RGB Fusion. The result is a
one-seed train400 development pilot on a non-scene-disjoint, repeatedly
examined set. See
`docs/reports/rgbtdroneperson_thermal_highres_stride8_pilot_2026-11-04.md`.

## 2026-11-05 — Stride-8 Thermal Validation GO; Fusion Blocked at Coordinate Gate

Ran a second matched train400/two-epoch seed for the genuine stride-8 thermal
CNN and CNN+MVR arms. CNN+MVR consistently beat CNN-only: seed 20261104 AP/
recall was 0.04774/0.03479 versus 0.02969/0.02216; seed 20261105 was
0.05024/0.03969 versus 0.03223/0.02620. Both CNN+MVR seeds met the FP budget
(0.255/0.270 FP/image), improved both native size groups, and retained about
68% pre-NMS IoU50 coverage. **Thermal architecture validated across two
seeds.**

Uncached end-to-end MPS timing over 50 calibration images was 0.266 s/image
(3.75 FPS), including 9.5 ms preprocessing, 229.5 ms DINOv3, 5.4 ms MVR,
8.2 ms detail CNN, 8.5 ms fusion+FCOS and 5.2 ms decode/NMS. Observed MPS
allocation was 1.50 GB.

Completed a separate RGB-coordinate pilot using the only available visible
labels: 1,013 official-training images split 400/100/513 without crossing
paired pHash near-duplicate groups. RGB AP/AP75/AR100/recall was
0.07322/0.00999/0.18431/0.07975 at 0.3567 FP/image. This result is
modality-specific and not scene-disjoint.

**Fusion stopped before training.** Full validation labels are thermal-only;
RGB-coordinate labels exist only for the 1,013 training subset, and no
GT-independent RGB-to-thermal transformation/calibration is available.
Same-coordinate evaluation is invalid given the audited 12.04/23.31 px
median/p95 shift. Status: **INCONCLUSIVE/BLOCKED at the common-coordinate
gate**, not a Fusion performance NO-GO. See
`docs/reports/rgbtdroneperson_stride8_validation_to_fusion_2026-11-05.md`.

## 2026-11-05 — ForestPersons Genuine Stride-8 RGB Detail Pilot NO-GO

Transferred the RGBTDronePerson high-resolution design to ForestPersons: a
genuine RGB-pixel stride-8 CNN branch plus frozen Full-MVR stride-16 context
and FCOS. This is distinct from the historical stride-16 feature-upsample
adapter. Seven focused tests and a two-image MPS optimizer smoke passed. The
exact existing shared-FCOS control was reused because source checkpoint,
train400 records, seed, two epochs/800 steps, optimizer, losses and evaluation
protocol match.

On calibration200-locked val600, control/high-resolution AP was
0.35484/0.22750, AP75 0.23447/0.08263, AR@100 0.48238/0.39573 and recall
0.84780/0.68625. R20/R40 fell 0.64368/0.81765 to 0.49425/0.61176. Raw
IoU75 coverage fell 524 to 487 GT and post-NMS IoU75 coverage 320 to 203.
Center and box-scale errors worsened. High-resolution recovered 14 control
misses but lost 135 control detections. Calibration-locked FP/image was
0.435/0.468, so neither arm met 0.425 on val600.

The new arm used 616,614 trainable parameters, 452.4 s training time and
3.56 GB observed training MPS allocation. Matched uncached latency was
0.438/0.470 s per image (+7.2%). **NO-GO:** ForestPersons already has strong
stride-16 raw coverage and val600 contains only one COCO-small GT; the RGBT
tiny-target benefit did not transfer. Holdout1200 and scene216 were not run.
See `docs/reports/forestpersons_mvr_highres_stride8_pilot_2026-11-05.md`.

## 2026-11-05 — RGBTDronePerson Image-Only Registration Pilot NO-GO

Implemented and ran a bounded RGB-to-thermal registration pilot on 24
deterministically, filename-only selected official-training pairs (12
development, 12 held-out diagnostic). Transform fitting used pixels only;
person boxes were loaded only after the development method-lock decision.
Four synthetic coordinate/warp tests passed.

No candidate reached the predeclared 80% development success gate. Phase
translation succeeded on 7/12 pairs, mutual-information translation 8/12,
patch translation 1/12, local patch alignment 6/12, and patch-RANSAC
affine/homography 0/12. Therefore no method was locked. On held-out successful
subsets, phase translation changed median center error 11.31 to 9.85 px but
p95 worsened to 23.54 px; mutual information worsened 11.40 to 15.62 px and
local alignment 12.06 to 17.94 px. Content similarity improvement did not
establish geometric correctness.

**NO-GO for registration-dependent Fusion.** Residuals are not reliably
stride-8 compatible, affine/homography lacks stable cross-modal support, and
the release has no independent landmarks or calibration. Continue thermal
detection independently; require author-supplied calibration/rectification,
verified landmarks, or a demonstrably registered dataset before RGB feature
warping. See
`docs/reports/rgbtdroneperson_registration_pilot_2026-11-05.md` and canonical
outputs under `outputs/rgbtdroneperson/registration_pilot_20261105_rerun2`.

## 2026-11-05 — RGBTDronePerson Full-Scale Thermal Stride-8 Training GO

Scaled the validated thermal stride-8 CNN + frozen DINOv3 Full-MVR + FCOS
architecture without model changes. The preserved calibration100 and a paired
pHash exclusion removed 115 calibration-near-duplicate images, yielding 4,685
training images with zero train/calibration overlap. Reused 1,725 caches and
generated only 4,285 missing thermal context caches (7.19 GB); no RGB/Fusion
cache was generated. Focused tests passed and the MPS smoke had finite losses
and gradients.

Two resumable epochs completed in 603.2 s (2,344 optimizer steps), with loss
falling 1.25779 to 1.04989. On calibration100, threshold 0.655 gave 0.400
FP/image. On locked near-duplicate-filtered val1172, train4685 achieved AP
0.12730, AP50 0.45482, AP75 0.02214, AR@100 0.27932, recall 0.12508,
`<16 px` recall 0.09488, `16–32 px` recall 0.16911 and 0.3490 FP/image.
Pre-NMS IoU50/75 coverage reached 83.73/30.55%, and post-NMS coverage
73.90/14.60%.

The official-val1225 diagnostic was consistent: AP 0.12240, recall 0.11314,
tiny recall 0.08496 and 0.3886 FP/image. End-to-end MPS latency was 0.255
s/image (3.92 FPS) and 1.50 GB. Compared with the stronger train400 seed,
AP improved +0.0771, recall +0.0854 and tiny recall +0.0700 while retaining
the FP budget. **GO for data scaling and retain as the strongest thermal-only
Phase 4 baseline.** Absolute AP75 remains low and evaluation is not verified
scene-disjoint. RGB-thermal Fusion remains registration-blocked. See
`docs/reports/rgbtdroneperson_thermal_highres_full_train_2026-11-05.md`.

## 2026-11-05 — Full-Scale Thermal Detector Error Analysis

Reused the fixed train4685 checkpoint, saved post-NMS predictions and locked
0.655 calibration threshold. One minimal cached-context val1172 pass recovered
raw-grid/top-300/NMS stage diagnostics without persisting a new feature or raw
candidate cache. Two focused one-to-one oracle/coordinate tests passed.

The dominant operating bottleneck is confidence/quality ranking. Of 11,641
GT, 7,147 (61.40%) have an IoU50 top-100 candidate that falls below the locked
threshold; only 1,456 survive. Raw-grid independent IoU50 coverage is 88.25%,
top-300 one-to-one oracle recall 83.72%, post-NMS 74.58%, top-100 73.90%, and
operating recall 12.51%. NMS costs 1,064 oracle matches/9.14 recall points;
max-100 costs only 79/0.68 points. IoU75 oracle coverage falls 30.55% to
14.69% through NMS and 2.89% at the operating threshold.

Score-IoU Spearman correlation is 0.387. Valid top-100 matches have median
score 0.544, below threshold; operating TP/FP median scores overlap at
0.697/0.685. Of 409 FP, 308 overlap GT at IoU 0.10–0.50 (localization) and
101 are background-like; no operating duplicates remain after NMS. Median
center error is already ~1.3 px, but tiny boxes are over-sized (median area
ratio 1.239) and 16–32 px boxes slightly under-sized (0.886).

Recommendation: **A — one training-only quality-aware candidate-ranking
experiment**, preserving boxes and the 0.425 FP budget. Do not merely lower
the threshold, and report ranking gains separately from NMS/localization.
Resolution is not the first priority because raw IoU50 coverage is already
high. See
`docs/reports/rgbtdroneperson_thermal_full_error_analysis_2026-11-05.md`.

## 2026-11-05 — Thermal Quality-Aware Ranking Pilot

Completed one bounded 10,817-parameter proposal-quality MLP while freezing the
full thermal detector and every box coordinate. Fit/monitor/calibration data
were separated by training-derived ten-frame groups; thresholds came only from
calibration100. Six focused tests and a real MPS optimizer smoke test passed.

On locked near-duplicate-filtered val1172, original / quality-rerank /
quality-NMS recall was 0.12508 / 0.13710 / **0.14183**, with FP/image 0.34898 /
0.36860 / **0.38652**. Quality NMS improved AP 0.12730 -> 0.13090, AP50
0.45483 -> 0.46254, AP75 0.02214 -> 0.02272, tiny `<16 px` recall 0.09488 ->
0.11087, and 16–32 px recall 0.16911 -> 0.18708. It recovered 500 GT and lost
305 versus control (net +195). Score–IoU Spearman rose 0.3864 -> 0.5513.

Decision: **narrow GO as an optional ranking mode**, not a localization fix.
Post-NMS IoU75 coverage fell 0.1460 -> 0.1426 and AR@100 was flat/slightly
lower, so no further NMS/ranking search is authorized. Independent
sequence-disjoint confirmation is required before operational use. See
`docs/reports/rgbtdroneperson_thermal_quality_ranking_pilot_2026-11-05.md`.

## 2026-11-05 — Thermal Bounding-Box Geometry Correction

Completed a fixed four-arm global geometry experiment without detector or
quality-head retraining. Width/height multipliers 0.96788/0.92380 were fit from
3,856 one-to-one IoU50 matches on 400 training-only images whose ten-frame
groups excluded quality-fit, quality-monitor and calibration100 groups. No
factor sweep or validation tuning was performed. Eleven focused tests passed.

On locked val1172, correction normalized median top-300 area ratio 1.073 ->
0.997 and improved raw IoU50 coverage 0.8825 -> 0.8918, but raw IoU75 fell
0.3413 -> 0.3324 and post-NMS IoU75 0.1460 -> 0.1218. Original-score AP/AP75 /
recall changed 0.12730/0.02214/0.12508 -> 0.10835/0.01500/0.10910. Geometry +
Quality NMS reached AP/AP75/recall 0.11337/0.01545/0.12404 at 0.42406 FP/image,
worse than Quality NMS alone at 0.13090/0.02272/0.14183 and 0.38652 FP/image.

Decision: **NO-GO and close global thermal geometry modifications**. A better
aggregate median area does not improve per-instance high-IoU localization;
the mixed tiny/small/crowd population has heterogeneous scale errors. Do not
retune on val1172 or train another corrected-box quality variant. See
`docs/reports/rgbtdroneperson_thermal_geometry_correction_pilot_2026-11-05.md`.

## 2026-11-05 — Phase 5 End-to-End Inference Profiling

Profiled the established ForestPersons Frozen Full-MVR FCOS and full-scale
RGBTDronePerson thermal stride-8 pipelines in separate MPS processes. Each used
three warm-ups and 36 measured inferences (12 fixed images x three repeats),
with synchronized per-stage timing and a separate minimally synchronized
end-to-end pass. Four focused instrumentation/token-semantic tests passed.

Forest median/p90/p95 latency was 436.87/439.08/440.20 ms (2.29 FPS), with
2.265 GiB peak MPS driver allocation. Thermal was 241.56/245.29/248.66 ms
(4.14 FPS), with 1.399 GiB. Optional Quality NMS was 241.31 ms median, an
effectively zero difference within measurement noise. DINOv3 alone took
403.21 ms (91.7% of synchronized total) on Forest and 211.34 ms (86.5%) on
thermal. MVR+FCOS is not the primary compute bottleneck.

Current-run instrumented/direct outputs were exact. Forest matched saved
predictions within 6.1e-5 px. Thermal matched historical prediction sets
order-invariantly within 0.00235 px and 8.4e-5 score; index ordering varied for
near-tied candidates. No unsupported MPS operation or fallback was observed.

Recommendation: **one controlled FP16 mixed-precision inference pilot** before
INT8 or distillation. It directly targets the dominant backbone and activation
memory. Do not optimize the head first. See
`docs/reports/phase5_end_to_end_inference_profiling_2026-11-05.md`.

## 2026-11-05 — Phase 5 FP16 Mixed-Precision Inference Pilot

Completed the bounded correctness gate for ForestPersons and the shared
DINOv3 backbone before any full benchmark. MPS autocast left DINOv3 and
Full-MVR in FP32 but produced non-finite FP16 FCOS outputs: the smoke image
returned 0 candidates versus 61 from the matched FP32 reference. Explicit
FP16 DINOv3 was also invalid: the embedding state was finite, while the first
transformer block output was entirely non-finite. Restoring all LayerNorm
modules to FP32 did not resolve it.

Decision: **NO-GO for current PyTorch/MPS FP16 inference**. Thermal profiling
and val600/val1172 accuracy runs were stopped because both pipelines share the
failed backbone gate; no invalid speedup or accuracy metrics are reported.
Prediction validation now rejects empty smoke outputs and three focused tests
pass. See
`docs/reports/phase5_fp16_mixed_precision_pilot_2026-11-05.md`.

## 2026-11-05 — Phase 5 Lightweight Backbone Feasibility

Completed a no-training FP32 MPS study of DINOv3 ViT-S early exit and locally
available lightweight backbones. Truncated depths 3/6/9/12 all produced finite
384-channel stride-16 features. On the fixed Forest input, depth-9 reduced
backbone median latency from 395.53 to 297.36 ms (24.8%); on thermal it reduced
208.23 to 158.57 ms (23.9%). Parameter count fell 21.60M -> 16.27M, but peak
MPS driver allocation improved only 0.5% Forest and 2.8% thermal because large
token-grid activations/workspace dominate.

No smaller pretrained DINOv3 is available locally. The local YOLO11n backbone
is MPS-compatible and very small (1.365M backbone parameters; 7.16 ms smoke),
but its stride-8/16/32 channels and semantics are not compatible with trained
Full-MVR/FCOS weights and require a new adapter or distillation. Existing
CNN-only evidence does not support dropping DINO context directly.

Recommendation: **one matched depth-9 MVR-3 pilot**, not distillation yet.
Depth 9 preserves the feature grid and offers a measured ~24% backbone speed
reduction; it requires a new three-level MVR readout and retrained head, so no
detection accuracy claim is made here. See
`docs/reports/phase5_lightweight_backbone_feasibility_2026-11-05.md`.

## 2026-11-05 — Phase 5 Depth-12 vs Depth-9 MVR-3 Pilot

Completed matched two-epoch FP32 pilots with frozen DINOv3 and relative-third
MVR-3 layers (4/8/12 versus 3/6/9). Initialization, data order, optimizer,
losses and exposure matched within each dataset; four focused tests passed.

On Forest holdout1200, depth 9 reduced median end-to-end latency 437.81 ->
377.81 ms and improved AP/AP75/AR100 0.24295/0.09827/0.40144 ->
0.25427/0.11194/0.41170. Recall fell 0.71116 -> 0.70157 and R20 fell
0.45748 -> 0.40762; FP/image was 0.39583. **Forest NO-GO** due to the material
R20 loss and only 13.7% median speedup.

On thermal val1172, depth 9 reduced latency 247.74 -> 201.45 ms and improved
AP75/AR100/recall 0.01584/0.27236/0.03728 -> 0.02037/0.28218/0.04716;
FP/image was 0.22952. This is a bounded matched-ablation GO signal, but both
MVR-3 arms remain much weaker than the established Full-MVR thermal detector.

Overall decision: **NO-GO as an established-detector replacement**. Preserve
depth-9 as a research checkpoint; do not automatically extend training. See
`docs/reports/phase5_depth12_vs_depth9_mvr3_pilot_2026-11-05.md`.

## 2026-11-05 — ForestPersons Heavy-Occlusion Overlap Study

Completed a saved-prediction-only YOLO11s versus Frozen Full-MVR analysis on
the matched holdout1200 at calibration-established thresholds 0.04/0.59. No
inference, retraining or holdout tuning was performed. Two focused tests pass.

At IoU 0.50 one-to-one matching, 1,168 GT were detected by both models, 156 by
YOLO only, 55 by Frozen MVR only and 82 by neither. Frozen MVR's unique set is
strongly relevant to occlusion: 29 visibility-20 and 13 visibility-40 GT. The
non-deployable oracle union reaches recall 0.9439, R20 0.8710 and R40 0.9212,
versus YOLO 0.9062/0.7859/0.8818. Seventy visibility-20/40 people remain missed
by both.

Saved-candidate diagnostics show that Frozen MVR rarely has no spatial overlap
(2/238 misses below IoU 0.10); its misses are split between 133 IoU>=0.50
candidates that fail the operating match and 103 IoU 0.10-0.50 localization
cases. These are post-NMS candidate diagnostics, not raw-proposal absence.

Decision: **GO only for a separately approved targeted complementary-candidate
verification pilot** trained/tuned without holdout1200. Naive union, WBF and
another threshold/score fusion remain NO-GO; historical Selective B is retained
as an optional recall mode but lowered AP/AR. See
`docs/reports/forestpersons_heavy_occlusion_overlap_2026-11-05.md`.

## 2026-11-05 — Standalone DINOv3 Occlusion-Aware Improvement Recommendation

Completed a no-training review of the remaining standalone Full-MVR FCOS
directions. True visible-part supervision is unavailable: all 145,816 official
train annotations provide boxes plus pose/visibility metadata, but none provide
segmentation masks or keypoints. Native intermediate layers, multiscale/
resolution paths, regression/assignment changes, RoI refinement, ranking,
augmentation and ForestPersons multi-view alternatives are already completed
or blocked and should not be repeated.

The one recommended bounded experiment is **Visibility-Conditioned Patch-
Contrastive LoRA (VCPC-LoRA)**. It would add a training-only MIL contrastive
loss that aligns real low-visibility box tokens with train-derived visibility-
100 same-pose DINOv3 prototypes and separates them from annotated-background
annuli. FCOS, Full-MVR and deployable inference remain unchanged; no YOLO or
external supervision is used. This is weak box-supervised foreground learning,
not true part supervision.

Proposed comparison: existing matched two-epoch q/v LoRA control versus one
same-seed train5000 VCPC-LoRA arm, calibration200-only threshold selection and
val600 development, with scene216 used only after a GO. Estimated candidate
cost is 4–5 hours training plus evaluation and about 11.9 GiB peak MPS memory.
No implementation or training was performed. See
`docs/reports/dinov3_visibility_conditioned_patch_contrastive_recommendation_2026-11-05.md`.

## 2026-11-06 — Visibility-Conditioned Patch-Contrastive LoRA Pilot

Completed the bounded train5000 two-epoch VCPC-LoRA experiment against the
verified historical standard q/v LoRA control. Patch mapping, conservative
outside-box negatives, pose prototypes, finite loss and gradients passed nine
focused tests plus a real two-step MPS smoke. Training manifest, initialization,
settings, 2,500 optimizer steps and sample order matched exactly. VCPC used
2,863 low-visibility bags per epoch; training took 3.55 h and peaked at 11.89
GiB MPS with no non-finite values or gradient clipping.

Calibration200 selected threshold 0.57 for both arms at 0.405/0.410 FP/image.
On locked val600, standard LoRA versus VCPC produced AP 0.3652/0.3623, AP75
0.2722/0.2635, AR@100 0.4873/0.4854, recall 0.8718/0.8705, R20
0.6954/0.7069, R40 0.8471/0.8471, and FP/image 0.4800/0.4733. VCPC recovered
4 GT and lost 5. Pre/post-NMS IoU75 coverage changed 540/340 to 539/331.

Decision: **NO-GO**. The +0.0115 R20 signal did not compensate for lower AP,
AP75, AR, overall recall and accurate-box coverage, and both arms exceeded the
locked 0.425 FP budget on val600. Do not extend seeds or epochs automatically.
See `docs/reports/dinov3_vcpc_lora_pilot_2026-11-05.md`.

## 2026-11-06 — Multi-View Detection Feasibility Study

Completed a bounded correspondence-focused review of ForestPersons, AOS, SARD,
Weitefeld, RGBTDronePerson and the deferred DINO-WM direction. No training,
inference, download or pseudo-track construction was performed.

Decision: **CONDITIONAL GO for AOS only**. AOS is the sole local dataset with
genuine calibrated overlapping flights (18 scenes, 6,271 synchronized raw
RGB/thermal pairs, poses, calibration, COLMAP and KML). Raw-view person
evaluation remains blocked by absent terrain/focal-surface geometry, exact
virtual-camera/integral configuration, source-view ordering and original 3D
person contours or raw-frame labels. Official integral images remain valid only
within their released coordinate system and represent 18 independent scenes,
not 9,612 independent observations.

ForestPersons image-only grouping has already been exhausted: equal averaging
failed on benchmark49, selective fusion added no V20/V40 value, and learnable
fusion matched single-view with zero rescued GT. No person IDs, poses,
timestamps or calibration exist. After storage cleanup, all 435 protected
train-group images remain, but 85/147 benchmark49 views and all 24 pilot8 views
are absent; historical results remain preserved but cannot be rerun locally.
SARD lacks tracks/geometry, Weitefeld has zero confirmed people, and
RGBTDronePerson is misaligned multimodal pairing rather than true multi-view.

Next action: request the four exact AOS metadata packages, then pass a
geometry-only reprojection/annotation-linkage gate before any detector pilot.
See `docs/reports/multiview_detection_feasibility_2026-11-06.md`.

## 2026-11-10 — Supervisor Directions: Tracking, ETRI Data and Decoder Feasibility

Promoted W&B to a required workflow dependency for all active local training,
evaluation and optimizer-smoke entry points. Online mode is the default;
offline mode must be selected explicitly. Initialization failures abort before
model work, and no dataset/image/checkpoint/artifact upload API is used.
Training losses/configuration and canonical AP/AR, recall, visibility recall
and FP/image metrics are supported. W&B 0.31.0 was installed in the isolated
DINOv3 environment; dependency checks pass. Metrics-only offline and online
smokes completed, with the online run synced to project `logxy` as `tfb832gu`
and zero media/artifact uploads. Six focused tests pass. See
`docs/reports/wandb_integration_2026-11-10.md`.

Completed bounded official-source audits for ETRI ForestPersonsIR and
ForestBelongings without downloading gated data. ForestPersonsIR publicly
declares thermal COCO person boxes, poses standing/sitting/lying and visibility
20/40/70/100, but its card and unauthenticated file inventory are inconsistent;
actual JSON/schema, resolution and RGB pairing remain unverified. ForestBelongings
declares 31,897 RGB images, sequence-level splits and seven categories, making
it suitable for a person false-positive attribution audit after access. Both
are gated CC BY-NC-SA 4.0 non-commercial datasets; no local files were found.

Prepared, but did not execute, a sequence-safe ForestPersonsIR thermal baseline
and a YOLO11s versus Frozen-MVR belongings-confusion audit. Current RGB
ForestPersons metadata was verified to use poses standing/sitting/lying (not
walking), visibility 20/40/70/100, seasons summer/winter/fall, weather
clear/rain and places forest/valley/road.

Also completed a saved-prediction-only val600 subgroup analysis at fixed
historical thresholds. YOLO versus LoRA Full-MVR recall was 0.7701/0.6667 at
visibility 20 and 0.8765/0.8059 at visibility 40. DINO recall by pose was
0.8294 lying, 0.8504 sitting and 0.8571 standing; season results were 0.7903
fall, 0.8485 summer and 0.8710 winter. These are exploratory val600 results,
not scene-independent conclusions. See
`docs/reports/forestpersons_pose_environment_visibility_analysis_2026-11-10.md`.

Reviewed Dino U-Net (arXiv:2508.20909). Its frozen DINOv3, adapter, FAPM and
U-Net decoder target segmentation. The official adapter requires compiled
MultiScaleDeformableAttention/CUDA and is not a direct MPS-compatible component.
A standard-PyTorch FAPM-inspired detection decoder is feasible but would be an
adaptation and overlaps prior negative stride-8/FPN work; status remains
PROPOSED, with no implementation or training. The prioritized next step is
gated ForestPersonsIR access/schema validation followed by the bounded thermal
baseline.

## 2026-11-10 — Authenticated ETRI Dataset Access and Schema Validation

Verified the existing Hugging Face login can read both gated ETRI repositories
without exposing or changing credentials. Only metadata, README/license,
annotation files and three tiny ForestPersonsIR modality samples were fetched;
no full dataset was downloaded. Technical access does not clear the licensing
gate: both datasets are CC BY-NC-SA 4.0 with additional non-commercial trained-
system restrictions, so company/internship training and inference remain
blocked until the intended use is confirmed as permitted or separately licensed.

ForestPersonsIR revision `19ae63e` declares 64,142 COCO images, but the current
repository contains only 16,255 JPEGs, leaving 47,887 declared files absent.
The present release is mixed: 9,347 verified grayscale thermal renderings and
6,908 RGB-camera frames. The usable thermal portion has 6,583/1,388/1,376
train/val/test images in 13/3/3 exact sequence directories. Pose and visibility
are encoded in category names, not separate fields; the present thermal subset
contains standing/lying and visibility 20/40/70/100, but no sitting. The JSON
also contains 38 undeclared string `face` annotations and 20 zero-area train
boxes. No paired IDs, timestamps, calibration or transforms establish RGB–IR
alignment, so only thermal-only detection is valid.

ForestBelongings revision `380f4c8` matches the declared 31,897 RGB images,
250 exact sequence IDs and seven COCO categories. It has no structured pose,
visibility, season or environment fields. Exact sequence IDs do not cross
splits, but one same date/team/Valley Spot1 descriptor occurs in both train and
validation, so physical scene independence is not proven without image-level
duplicate analysis. The minimum unbiased belongings-confusion payload is the
complete validation slice: 4,486 images plus the 1.84 MB val JSON (~1.38 GB).
See the updated ForestPersonsIR and ForestBelongings feasibility reports.

## 2026-11-10 — DINOv3 Full-MVR Lightweight U-Net Decoder Pilot

Completed the authorized matched two-epoch train5000 pilot. The new
MPS-compatible variant keeps DINOv3 frozen, preserves the trained Full-MVR
readout and shared FCOS losses, and adds a learned stride-8 decoder: a
384→128 Full-MVR bottleneck plus independent 384→32 blocks 3/6/9 skip paths,
2× transposed-convolution upsampling and 224→384 convolutional fusion. It is a
detection adaptation only; no segmentation, FAPM, adapter or deformable
attention was introduced.

Nineteen focused tests and a real two-image MPS/W&B optimizer smoke passed.
The one-pass frozen-feature cache regenerated 5,000 train, 200 calibration and
600 val entries (53 GB). The main run completed 10,000 steps with loss
0.6483→0.6158 in 1,082.3 s and 1.111 GiB peak MPS driver memory. Online W&B
training/evaluation runs are `kdfgvcab` and `aagbhasq`; both uploaded metrics
and metadata only, with zero media/artifacts.

On val600, matched shared control versus decoder produced AP 0.3427/0.2768,
AP75 0.2254/0.1546, AR@100 0.4810/0.4372, recall 0.8251/0.6929, R20
0.6034/0.4713 and R40 0.7941/0.6353. Calibration-locked FP/image was
0.4233/0.3300. Raw all-cell IoU75 coverage rose slightly 527→533, but post-NMS
coverage fell 316→262; 16 GT were gained and 115 lost. Parameters increased
923,622→1,867,494 and cached head latency 10.56→29.43 ms/image.

Decision: **NO-GO**. The decoder met the FP budget but materially degraded
localization, ranking, overall and low-visibility recall while doubling
parameters and nearly tripling head latency. Do not extend epochs, seeds,
holdout evaluation or the full Dino U-Net architecture automatically. See
`docs/reports/dinov3_unet_decoder_pilot_2026-11-10.md`.

Post-pilot saved-artifact analysis confirmed that tensor shapes and skip-grid
alignment were correct and raw dense geometry was almost unchanged (IoU75 GT
coverage 527->533). The failure occurred mainly after candidate scoring,
top-300 selection and NMS: saved IoU75 coverage fell 316->262, and operating
false negatives with a valid but below-threshold candidate rose 84->163.
Visibility-20 saved IoU50/75 coverage changed 148/46->145/42; visibility-40
changed 158/57->149/44. The artifacts cannot isolate NMS from top-k/filtering,
so no NMS-only claim is made.

The official Dino U-Net differs materially: its frozen DINOv3 is coupled to a
raw-image spatial-prior module, multi-scale deformable interactions, FAPM and a
multi-stage segmentation decoder with real stride-4/8/16/32 features. The
official deformable operator is CUDA-only; mask/deep supervision is unavailable
for ForestPersons. A non-deformable RGB stride-8 analogue was already NO-GO on
ForestPersons. Final decision remains **NO-GO: close decoder development**;
there is no justified follow-up training experiment. W&B remains mandatory for
future approved experiments.

## 2026-11-10 — DINOv3 Detection-Decoder Family Feasibility Audit

Completed a bounded paper, implementation and local-environment audit of
DEIMv2, Meta's official DINOv3 detector, Plain-DETR, RF-DETR adaptations,
Mask2Former and Dino U-Net. No training, inference, downloads, checkpoint
changes or holdout1200 access occurred.

Only DEIMv2-S is locally executable: official code, environment and COCO
weights are present, and its earlier MPS/CPU-fallback smoke succeeded. It is a
192-d ViT-Tiny distilled from DINOv3-S, not the current DINOv3 ViT-S/16, so a
future run is a system-level pretrained-detector comparison rather than a
decoder-only ablation. Execution remains conditional on the non-commercial
license gate and mandatory fail-closed online W&B integration; the local DEIM
entry points are not yet W&B-covered.

Meta's official DINOv3 detector is a heavily modified Plain-DETR released only
with ViT-L+/16 and ViT-7B/16 detector constructors. Compatible detector weights
are absent locally; ViT-7B is impossible in 16 GB and ViT-L+ train5000 training
is not credible on the M4. Official RF-DETR uses DINOv2 or PE-Core, not DINOv3;
a DINOv3 version would be a custom, uninitialized adaptation. DINOv3 +
Mask2Former is blocked by box-only supervision, large backbones and CUDA/custom
deformable operators. Dino U-Net remains closed NO-GO.

Ranked recommendation: after licensing and W&B gates, one bounded two-epoch
DEIMv2-S train5000 run using official 640 preprocessing, calibration200-only
threshold selection and val600 evaluation. Do not present pretrained-model
differences as decoder effects. See
`docs/reports/dinov3_detection_decoder_family_feasibility_2026-11-10.md`.

## 2026-11-10 — U-Net Decoder Saved-Prediction Postprocessing Audit

Completed a val600-only audit from the preserved matched control/decoder COCO
prediction JSONs and existing aggregate raw-grid diagnostics. No inference,
training, checkpoint change, download or holdout1200 access occurred.

Raw IoU50/75 GT coverage was 734/527 for the shared control and 730/533 for the
decoder. After the common 0.001 floor, top-300 and NMS path, coverage was
702/316 versus 682/262: the combined high-IoU loss increased from 211 to 271
GTs. Exact NMS-only attribution is impossible because per-candidate pre/post-NMS
identities were not retained.

Among saved boxes, correct-score medians were similar (0.762 control, 0.746
decoder), but incorrect-score medians shifted from 0.166 to 0.316. At the
calibration-locked <=0.425 FP/image operating points, recall/R20/R40 was
0.8251/0.6034/0.7941 for the control versus 0.6929/0.4713/0.6353 for the
decoder. Even a non-deployable val600-selected decoder threshold at the cap
reached only 0.7196/0.5057/0.6647. Visibility-20 saved IoU50/75 coverage fell
148/46 to 145/42; visibility-40 fell 158/57 to 149/44.

Decision: **NO-GO for postprocessing-only decoder rescue.** Threshold changes
cannot recover recall or AP75 within the FP budget, and retained artifacts do
not support a defensible NMS-policy search. See the saved-prediction audit
section in `docs/reports/dinov3_unet_decoder_pilot_2026-11-10.md`.

## 2026-11-10 — ForestPersonsIR Bounded Thermal-Only Baseline

The user reported intended-use authorization for the LogXY research; written
authorization was not independently verified. Prepared a deterministic,
sequence-disjoint thermal subset from the accessible official revision:
train400 sequence 060, calibration100 sequence 056, and val600 sequences
052/073/077. All 1,100 selected 640×480 images were readable 8-bit intensity
images with equal stored channels; no selected face/non-positive/out-of-bounds
boxes or exact duplicate images were found. Physical scene independence beyond
the sequence IDs is not proven.

Completed matched RGB-trained zero-shot evaluations with online, fail-closed
W&B tracking. On val600, YOLO11s achieved AP/AP75/recall
0.6265/0.7775/0.9750, but its calibration-selected threshold transferred to
0.755 FP/image and failed the 0.425 budget. Frozen DINOv3 Full-MVR achieved
0.2438/0.0952/0.7883 at 0.340 FP/image.

Because DINO met the budget and supported bounded cached-feature adaptation,
ran the single authorized fine-tuning arm: the RGB-initialized Full-MVR/FCOS
readout only, with DINOv3 frozen, train400 for two epochs. The adapted model
achieved AP 0.4783, AP75 0.3799, AR@100 0.5813, recall 0.9817, R20 0.9953,
R40 0.9967, and 0.395 FP/image. Lying/standing recall was 0.9913/0.9756.
Training and evaluation W&B runs were `p0fpllcy` and `3urzywz6`; zero-shot
runs were `2dht7aqo` and `8vsq2str`, with no media/artifact uploads.

Decision: **CONDITIONAL GO**. The large in-domain gain meets the operating
budget, but it is one seed across five sequence IDs. Next use the existing
fixed checkpoint and threshold once on untouched official thermal test
sequences, without retuning; do not scale training or fine-tune YOLO yet. See
`docs/reports/forestpersons_ir_thermal_baseline_2026-11-10.md`.

## 2026-11-11 — ForestPersonsIR Locked Official Thermal Test

Completed the single predeclared independent evaluation of the adapted DINOv3
Full-MVR/FCOS readout. Before inference, checkpoint SHA-256 was reverified as
`2d96582c6cdb8876b3985d1e75b3e4a0d2de24c4b6b48a4c9d9a8ce8f0267d34`
and the calibration100 threshold remained fixed at 0.60. No training, test
tuning or checkpoint change occurred.

The official test data comprises 1,376 images and 1,577 GT people from
previously untouched sequences 055/076/084. Sequence IDs, repository paths,
image IDs and exact image hashes have zero overlap with train400,
calibration100 or val600. All test images and annotations passed integrity
checks.

Locked test AP/AP50/AP75/AR@100 was 0.2460/0.6203/0.1404/0.3677. At threshold
0.60, TP/FP/FN was 1,148/1,040/429, recall 0.7280 (95% Wilson CI
[0.7055, 0.7494]) and FP/image 0.7558. R20/R40 was 0.7886/0.8917; lying and
standing recall was 0.7788/0.7150. Sequence 076 was the dominant failure
(AP 0.0873, recall 0.4795, 1.3053 FP/image), confirming strong unseen-sequence
domain sensitivity rather than a deployable validation gain.

Decision: **NO-GO for the current train400 adaptation as a general thermal
model**. It fails the locked FP/image ≤0.425 criterion and does not reproduce
val600 AP/localization. W&B run `8qszdcz9` logged metrics/configuration online
with zero media or artifact uploads. The test set is now observed and must not
be used for threshold selection or model development. See the locked-test
section in `docs/reports/forestpersons_ir_thermal_baseline_2026-11-10.md`.

## 2026-11-12 — ForestPersonsIR Thermal Lightweight U-Net Detection

Completed the requested matched train400/calibration100/val600 pilot without
accessing the previously observed official test sequences. The experimental
arm reused the frozen DINOv3 blocks 3/6/9/12, trained Full-MVR readout,
lightweight semantic-skip stride-8 decoder and unchanged shared FCOS losses.
It was initialized from the same RGB Full-MVR checkpoint and trained for the
same two epochs/800 image exposures as the existing thermal baseline.

Focused validation passed (24 tests; 14 repeated after adding pre-NMS coverage
diagnostics), and the real two-image MPS/W&B smoke was finite. Training loss
fell 0.7359→0.6702 in 64.24 s. W&B smoke/training/evaluation/end-to-end runs
were `476xn1qd`, `5pjmlqus`, `t836p8e9` and `us0wzjg1`; all logged only
metrics/configuration with zero media/artifacts. One superseded evaluation run
`3tg4ufrp` stopped on a report-only calibration-name key and changed no model.

On matched val600, baseline versus decoder AP was 0.4783/0.3732, AP75
0.3799/0.2122, AR@100 0.5813/0.4928, recall 0.9817/0.8950, R20
0.9953/0.9906, R40 0.9967/0.9241 and FP/image 0.3950/1.0767. Lying/standing
recall changed 0.9913/0.9756→0.9740/0.8455. Raw IoU50/75 GT coverage fell
600/530→584/429; post-NMS coverage fell 596/358→573/246. The decoder gained
only 4 operating-point GTs and lost 56.

Decision: **NO-GO**. The decoder worsens localization before postprocessing,
NMS compounds the loss, and the calibration-selected operating point violates
the FP budget. Do not extend this candidate or evaluate it on the observed
official test. Next perform only a segmentation-supervision feasibility gate:
the official ForestPersonsIR JSONs currently contain zero segmentation fields
or masks. See
`docs/reports/forestpersons_ir_thermal_unet_detection_pilot_2026-11-12.md`.

## 2026-11-12 — Phase 1 Benchmark Consolidation and Research Foundation

Completed an offline, additive consolidation without training, inference,
checkpoint loading, dataset changes or W&B activity. The experiment registry
remains authoritative. A generated inventory now preserves all 140 prior rows
plus the consolidation entry,
their actual statuses, paths, datasets and original metric notes. A separate
26-row normalized result index includes only metrics with explicit protocol
provenance and uses `unavailable` rather than inferred zeros.

The unified framework keeps COCO AP/AR, thresholded IoU50 operating metrics,
patch anomaly metrics, efficiency measurements and future segmentation metrics
separate. It rejects controlled comparisons when dataset, split, image set,
metric family, matching, candidate budget, threshold-selection protocol or
postprocessing provenance differs. RGB holdout1200, thermal development
val600, locked thermal test1376, cross-dataset, multiview and RGBTDronePerson
results remain separate result families.

Added reusable pose/visibility and pose×visibility aggregation with GT counts
and Wilson confidence intervals, ForestBelongings overlap-candidate validation
that requires human person/ambiguity review, and future Dice, mask IoU, mIoU
and HD95 interfaces. No U-Net, Dino U-Net or nnU-Net architecture was
implemented. Focused tests cover parsing, missing values, split detection,
comparison compatibility, duplicate IDs, subgroup intervals, belongings input
validation and segmentation metrics.

Outputs are under `docs/benchmarks/`; the technical report is
`docs/reports/logxy_phase1_benchmark_consolidation_2026-11-12.md`. W&B remains
mandatory and online by default for new experiments, but no run was created for
this offline reporting step. The original DINOv3/FCOS architecture, all
checkpoints, dataset splits and locked-test results are unchanged. Phase 2 has
not started.

## 2026-11-12 — Phase 1 Repository Finalization

Completed a safe repository cleanup and release validation without training,
inference, dataset changes, checkpoint changes, benchmark changes, or Phase 2
implementation. Removed only generated pytest/Python caches (about 4 MiB).
Preserved all source, configs, reports, metrics, W&B references, successful and
NO-GO experiments, datasets, checkpoints, predictions, and ignored local
artifacts. No research file was moved or renamed because existing registry,
report, and artifact references depend on stable paths.

Improved README/script navigation, documented the future segmentation layout,
and added the cleanup report at
`docs/reports/phase1_repository_cleanup_2026-11-12.md`. Release checks found no
secrets, forbidden binaries, model weights, datasets, archives, symlinks,
malformed JSON/CSV, or broken relative Markdown links in the publishable
candidate. Historical absolute artifact paths remain intentionally preserved
as provenance and are not portable defaults.

The maintained test suite passed with 387 tests and 3 skips. Static compilation,
core entry-point help checks, and Git whitespace checks passed. Repository-wide
pytest discovery additionally reaches three optional root/vendor tests whose
separate environments require Ultralytics or TensorBoard; this pre-existing
dependency boundary does not affect `tests/`. The main DINOv3 + Full-MVR +
FCOS architecture, dataset splits, thresholds, locked tests, and benchmark
values remain unchanged.

## 2026-11-16 — Phase 2 Original U-Net Thermal Segmentation Baseline

Started Phase 2 with a conventional standalone 2D U-Net, independent from the
DINOv3 + Full-MVR + FCOS detector. The annotation audit verified that the
bounded ForestPersonsIR development data contains 1,900 unique box instances
with pose/visibility but zero masks, polygons, RLEs or segmentation fields.
Accordingly, the experiment is explicitly box-supervised: rectangle-union weak
targets are used for optimization, and no genuine segmentation Dice/IoU/HD95
is claimed. Train400 sequence060, calibration100 sequence056 and val600
sequences052/073/077 remain disjoint; locked test sequences055/076/084 were not
accessed.

Implemented the original encoder–decoder U-Net, weak-target dataset, BCE+Dice
optimization, connected-component proposalization, coordinate mapping,
calibration-only parameter selection, derived-box evaluation and local
qualitative gallery under the dedicated segmentation directories. The model
has 1.942M parameters and trained for two epochs/800 exposures in 23.87 s with
0.229 GiB peak MPS driver memory. Online W&B smoke/training/evaluation runs are
`rejp8id7`, `chrfw6qv` and `5gt2hsnf`; zero media/artifacts were uploaded. Run
`azwqn1qh` stopped on a gallery-report slicing bug and is retained as an
interrupted run; the model was unchanged.

On val600, AP/AP50/AP75/AR100 was 0.3502/0.8693/0.1075/0.4287. The
calibration-selected confidence 0.88 produced recall 0.9050, R20 0.9390, R40
0.9043 and **1.11 FP/image**, failing the 0.425 budget. Thermal clutter and
fragmented components dominate false positives; weak rectangular supervision
does not yield reliable person boundaries. Decision: **NO-GO**. Do not start
Dino U-Net without genuine masks or an independently governed mask-annotation
subset. See
`docs/reports/forestpersons_ir_original_unet_segmentation_2026-11-16.md`.

## 2026-11-16 — Supervisor Priority: Thermal nnU-Net-Inspired Decoder

Completed one bounded nnU-Net-inspired thermal detection decoder using the
existing ForestPersonsIR development protocol. The implementation is explicitly
not the self-configuring nnU-Net segmentation framework: it transfers a
progressive contracting/expanding path, two-convolution InstanceNorm/LeakyReLU
blocks, concatenative skips and configurable widths to the box-supervised
Full-MVR + FCOS pipeline. DINOv3 remains frozen, historical checkpoints are
unchanged, and locked test sequences055/076/084 were not accessed.

Seventeen focused decoder/thermal/tracking tests passed. Online W&B smoke,
training, matched cached evaluation and end-to-end evaluation runs were
`32tw4wyw`, `pdaeb3a6`, `lln402si` and `l7bebiy3`, all with zero media/artifact
uploads. Training was finite for two epochs in 63.37 s; the checkpoint SHA-256
is `5707caef48961a2918f890877a0614974814cc4b04a0da852bf41105318e037b`.

On matched val600, baseline versus nnU-Net-inspired results were AP
0.4783/0.3627, AP75 0.3799/0.2077, AR100 0.5813/0.5020, recall
0.9817/0.8517, R20 0.9953/0.8451, R40 0.9967/0.9637 and FP/image
0.3950/0.5133. False negatives increased from 11 to 89. Raw IoU50/75 GT
coverage fell from 600/530 to 577/424, showing that localization regressed
before ranking and NMS. The model has 4.733M trainable parameters and measured
266.75 ms end-to-end median latency.

Decision: **NO-GO**. Do not extend training, add ablations or evaluate the
locked test. See
`docs/reports/thermal_nnunet_decoder_supervisor_experiment_2026-11-16.md`.

The paired ForestBelongings supervisor task remains **BLOCKED**. Only 12 MiB
of authenticated metadata/four COCO JSONs are local; no images are present.
The complete unbiased validation payload is approximately 1.38 GB, and no
ForestBelongings intended-use permission equivalent to the recorded
ForestPersonsIR approval exists. No download, inference, W&B run or
hard-negative training was performed. See
`docs/reports/forestbelongings_false_positive_supervisor_experiment_2026-11-16.md`.

## 2026-11-16 — Phase 3A Genuine Segmentation Dataset Research

Completed a bounded official-source dataset audit and implemented the genuine
pixel-mask benchmark foundation. No suitable genuine-mask dataset is currently
local. ForestPersons/ForestPersonsIR remain box-only and their historical
rectangle targets are explicitly weak supervision; they were not converted
into synthetic ground truth.

Selected UAVid2020 as the strongest verified RGB UAV human-semantic candidate,
PST900 as the strongest compact thermal human-surrogate segmentation candidate,
and ISIC 2016 Task 1 as the compact independent medical architecture check.
UAVid is CC BY-NC-SA and lacks verified pose/visibility labels; PST900 is
non-UAV and its official repository does not state a definitive data license;
ISIC 2016 is CC-0 but was not downloaded. No verified thermal UAV human
pixel-mask dataset was identified. These datasets remain separate benchmark
families and must not be pooled.

Added a versioned manifest loader, strict image/mask alignment and class-ID
validation, exact-duplicate and sequence-leakage gates, deterministic paired
augmentation, streaming Dice/IoU/mIoU/precision/recall and efficient HD95, plus
read-only validation and W&B-required saved-mask evaluation entry points. Five
focused synthetic-fixture tests pass. Synthetic fixtures test software only
and are never research labels.

Status is **PREPARED / BLOCKED (no local data)**. No training, inference,
checkpoint, research metric or W&B run was produced. The next authorized step
should be official ISIC 2016 acquisition and manifest validation; UAVid/PST900
require their respective license gates. Stop before Dino U-Net. See
`docs/reports/phase3a_genuine_segmentation_dataset_research_2026-11-16.md` and
`docs/reports/phase3a_genuine_segmentation_benchmark_preparation_2026-11-16.md`.

## 2026-11-16 — Phase 3B ISIC 2016 Genuine-Mask Original U-Net

Completed the first genuine pixel-mask benchmark using the official CC0 ISIC
2016 Task 1 release. All 900 training and 379 test image/mask pairs were
readable, non-empty, single-channel `{0,255}` masks with matching dimensions.
Four exact-image duplicate groups were found: three crossed official
train/test and one was within training. The four affected training records were
excluded so the complete official test remained locked and leakage-free. The
resulting deterministic split is train716/calibration180/test379; manifest
SHA-256 is
`f394598d4ad47c79ce82dffd05e27e6bec35989c2ce127dbddaa3ef625ff7a66`.

Trained the existing 1.943M-parameter Original U-Net at 256×256 with genuine
binary masks, AdamW, BCE+Dice, batch 4 and seed20261116. Early stopping selected
epoch 4 and stopped after epoch 9. Training took 311.04 seconds with 1.13 GiB
peak MPS driver allocation. Calibration180 selected threshold 0.60; official
test379 was evaluated once without tuning.

Test dataset-level Dice/lesion-IoU/mIoU/precision/recall are
0.8069/0.6763/0.7965/0.7917/0.8227. Mean-per-image Dice/IoU are 0.8514/0.7638.
Native-resolution HD95 is 133.99 pixels mean and 60.89 median with zero
undefined cases. Median synchronized model latency is 12.65 ms/image. Worst
cases confuse small lesions with dermoscope borders, colored stickers and
contact artifacts.

Online W&B smoke/training/evaluation runs are `gmf3830q`, `a7ix29wz` and
`iz37rqev`; all report zero media and zero artifact uploads. Decision: **GO as
a genuine medical segmentation baseline only**. It must not be compared as an
improvement over thermal person detection. Stop before Dino U-Net. See
`docs/reports/phase3b_isic2016_original_unet_2026-11-16.md`.

## 2026-11-16 — Phase 3C ISIC 2016 Dino U-Net-inspired Benchmark

Completed a separate genuine-mask medical segmentation benchmark without
changing any DINOv3/MVR/FCOS detection code or artifact. Source inspection of
the Dino U-Net paper and official repository confirmed the frozen DINOv3,
spatial-prior, deformable interaction, FAPM and U-Net components. The official
multi-scale deformable-attention extension is CUDA-only, so the implemented
model is explicitly **Dino U-Net-inspired**: it retains frozen DINOv3 ViT-S/16
blocks3/6/9/12, stride4/8/16/32 spatial priors, the FAPM formulation and
multiscale decoder, while replacing deformable interaction with MPS-compatible
gated convolutional alignment.

The Phase3B train716/calibration180/locked official test379 manifest and metric
implementation were reused unchanged. Training used seed20261116, 256x256,
AdamW, BCE+Dice, batch2, maximum20 epochs and patience5. Early stopping ended at
epoch12 and selected epoch7. Training took 651.52 seconds; peak MPS driver
allocation was 1.36 GiB. The model has 24.521M total parameters, of which
2.924M are trainable and 21.597M frozen. Checkpoint SHA-256 is
`4de96d693558e03b03997994fa42f114ce2f10ccbf03ae992fcf17375a57c342`.

Calibration selected threshold0.50. On the once-only official test379,
dataset-level Dice/lesion-IoU/mIoU/precision/recall are
0.9196/0.8511/0.9082/0.9205/0.9187; mean-image Dice/IoU are 0.9091/0.8438.
HD95 mean/median are 85.89/41.00 pixels with zero undefined cases. Median model
latency is 22.04 ms/image. Against the matched Original U-Net, dataset Dice
improved +0.1127 and lesion IoU +0.1748, while latency increased 74.2% and the
frozen backbone adds substantial total model size.

Online W&B smoke/failure-reproduction/batch2-smoke/training/evaluation runs are
`k00hs8bi`, `st7gyxrc`, `xmfdhc6c`, `6sklv3k4` and `6140no44`; zero media or
artifacts were uploaded. The stopped attempt exposed a non-contiguous MPS token
grid before its first optimizer step; the tensor-layout-only fix was tested and
the failed record preserved. Phase3C stops here with no LoRA/unfreezing or
person-detection claim. See
`docs/reports/phase3c_isic2016_dino_unet_2026-11-16.md`.

## 2026-11-16 — Phase 4 ForestPersonsIR Thermal DINOv3 LoRA

Completed a controlled q/v LoRA adaptation of the established thermal DINOv3
ViT-S/16 + Full-MVR + FCOS detector. The preserved thermal head initialized
both arms; a four-epoch matched frozen continuation isolates the effect of
73,728 trainable LoRA parameters. Train400 sequence060, calibration100
sequence056 and val600 sequences052/073/077 were unchanged. Locked test
sequences055/076/084 were not accessed.

Calibration-only checkpoint selection chose frozen epoch4 and LoRA epoch3.
On val600, matched frozen/LoRA AP is 0.4752/0.5083, AP75 0.4190/0.4884,
AR@100 0.5940/0.6170 and recall 0.9900/0.9917. Saved post-NMS GT IoU>=0.75
coverage improves 383/600 to 414/600. However, the calibration-selected LoRA
threshold transfers poorly: FP/image is 0.5917 versus the 0.425 target and
0.4150 for matched frozen. At a post-hoc equal-budget val diagnostic, LoRA
recall is 0.9883 versus frozen 0.9900; this threshold is not deployable or used
for selection. R20 remains 0.9953; R40 is 0.9967 versus frozen 0.9934.

LoRA training took 969.00 s with 3.36 GiB peak MPS allocation versus 457.84 s
and 1.46 GiB frozen; median inference latency is 274.16 versus 255.57 ms/image.
All smoke, training, calibration and evaluation runs were tracked online in
W&B group `phase4_thermal_dinov3_lora` with zero media/artifact uploads. The
result establishes a localization gain but leaves cross-sequence confidence
calibration and generalization unresolved. See
`docs/reports/phase4_thermal_dinov3_lora_2026-11-16.md`.

## 2026-11-17 — Phase 8 Thermal NMS and Localization Quality

Completed an inference-only postprocessing study on the preserved Phase 5
train1000 frozen and train3000 q/v-LoRA thermal detectors. The fixed protocol
used sequence056 fit50 only for audit, tune50 for method-specific threshold
selection, and repeatedly examined val600 sequences052/073/077 for exploratory
diagnostics. Locked sequences055/076/084 were not accessed. Detector weights,
box coordinates and historical results are unchanged.

Implemented optional all-grid raw-candidate export, exact candidate-index
tracking, hard-NMS suppressor attribution, linear/Gaussian Soft-NMS, fixed local
consensus scoring and a clearly isolated GT-IoU oracle. Initial exports exposed
two replay errors—validity filtering before top-k and NMS after coordinate
clipping—and were rejected. Corrected exports reproduce canonical outputs on
all 700 images for both models with zero box/count/order mismatches.

Raw/top-300 IoU75 coverage is 547 frozen and 563 LoRA; hard NMS retains only
442 and 461 while preserving all 600 IoU50-covered GT. Gaussian Soft-NMS
recovers postprocessing coverage to 498/508 and raises AR@100 from
0.6372/0.6605 to 0.6627/0.6795, but AP75 improves only
0.5622→0.5652 and 0.6095→0.6176. Frozen remains inside the FP budget at
0.3433/image; tune50-selected LoRA reaches 0.5850 and fails budget transfer.
Local consensus produces only small AP/AP75 changes. A learned quality model
was omitted because fit50 is too small and earlier quality evidence is
inconclusive or negative.

Hard NMS costs about 0.14 ms/image, local consensus about 1.52 ms and the Python
Soft-NMS implementations about 8.09–10.30 ms, versus inherited detector medians of
265.35/278.43 ms. Online W&B accepted runs are raw exports
`lwogxcjy`/`u7k32o0t` and analyses `ch12vf6z`/`jkc0vb0e`; no media or artifacts
were uploaded. Canonical hard NMS with historical Phase 5 thresholds remains
the reference. Further localization-quality work requires larger
sequence-diverse training-only data and a genuinely untouched acquisition, not
another val600 NMS sweep. See
`docs/reports/phase8_thermal_nms_localization_2026-11-17.md`.

## 2026-11-17 — Phase 8B Learned Thermal Localization Quality

Completed candidate-only linear and 32-hidden-unit MLP quality prediction for
the preserved Phase 5 train1000 Frozen and train3000 LoRA detectors. Detector
weights and boxes were unchanged. Each predictor used 480 fitting and 120
sequence-disjoint monitoring images; sequences055/076/084 were not accessed.
Frozen candidates are detector-out-of-sample (train3000 minus train1000), while
LoRA candidates are detector-in-sample and retain that generalization caveat.

On monitoring candidates, MLP predicted-IoU Pearson/pairwise inversion accuracy
was 0.9544/0.4061 Frozen and 0.9708/0.4949 LoRA. On exploratory val600,
historical→MLP-hard AP/AP75 changed 0.5435/0.5622→0.5520/0.5740 Frozen and
0.5780/0.6095→0.5890/0.6319 LoRA. Frozen MLP-hard remained under the pooled
budget at 0.3683 FP/image but retained 433 versus 442 post-NMS IoU75 GT and
reduced R20 to 0.9953. Every learned LoRA operating point exceeded 0.425;
linear-hard was lowest at 0.4717 FP/image. Quality+Gaussian gave larger
AP75/AR gains but failed the budget for both detectors.

The learned signal improves score ranking modestly but does not reproduce the
oracle coverage gain. Sequence052 remains the dominant FP-transfer failure.
Keep historical hard NMS and Phase 5 thresholds as operational references
until a genuinely untouched acquisition and detector-out-of-sample LoRA
quality pool exist. Final W&B runs are candidate exports
`kh6kgcua`/`7p2kypi6` and analyses `2zwhd3zy`/`pai56s5h`, with zero media or
artifact uploads. See
`docs/reports/phase8b_thermal_quality_prediction_2026-11-17.md`.

## 2026-11-19 — Phase 12 Web vs Satellite DINOv3

Completed the bounded architecture-matched frozen ViT-L/16 Full-MVR + FCOS
comparison requested in the original work plan. The canonical project model
remains web-pretrained ViT-S/16; Meta releases SAT-493M only for ViT-L/16 and
ViT-7B/16, so a pure ViT-S pretraining ablation is unavailable.

Both ViT-L arms used identical train400/two-epoch/short-side-336 settings,
fresh matched head initialization, layers 6/12/18/24, calibration200-only
threshold selection and val600 evaluation. Web versus satellite AP was
0.1736/0.0738, AP75 0.0450/0.0084, AR@100 0.3280/0.2450, recall
0.5541/0.3017, R20 0.3103/0.1494 and R40 0.4529/0.2000. Web remained within
budget at 0.3500 FP/image; the satellite calibration-selected threshold
transferred to 0.4317. Web was also stronger for lying, sitting and standing.

On a fixed 100-image aggregate feature audit, deeper web layers had materially
larger foreground/background centroid separation than satellite layers; this
is associative, not causal. Train times were 315.40/312.58 s, val inference
356.16/349.65 ms/image and peak MPS driver memory 2.27 GiB. Online W&B runs
were `qh9fj9by`, `onr21vwo`, `tgwe5a16`, `tpxiv2vm` and `utnnko4s`, with zero
media/artifact uploads. No new LoRA run was repeated and no thermal extension
was started. See
`docs/reports/phase12_satellite_vs_web_dinov3_2026-11-19.md`.

## 2026-11-21 — Phase 15 Remaining Datasets and Cross-Dataset Generalization

Completed the bounded remaining-dataset audit and two new zero-shot target
evaluations without training or checkpoint changes. NOMAD was verified as a
42,825-frame RGB aerial person dataset with boxes and ten-level visibility;
WiSARD as a 40.54 GB RGB/thermal wilderness release with 15,453 synchronized
pairs but unverified registration/imagery terms; and HERIDAL as a useful RGB
SAR benchmark whose original/modified package provenance and license remain
unresolved. None was downloaded under the available-space and licensing gates.

Acquired only the official Song et al. POP thermal validation/test subsets.
The 643,136,554-byte archive matched official SHA-256 and MD5 metadata. All
2,320 validation images/6,546 boxes and 900 test images/1,840 boxes passed
pairing, readability, coordinate, duplicate and scene-disjointness checks. The
adapter recomputes bbox area because every released COCO area value is wrong.

On POP T1–T3, strict source-threshold Frozen/LoRA AP was 0.0122/0.0128, AP75
0.0117/0.0130, AR@100 0.0339/0.0352, recall 0.0538/0.0543 and FP/image
1.1756/1.2256. POP-validation calibration met the budget on F13–F16 but
transferred to 0.9289/0.8411 FP/image and lower recall on test. T2 was the
dominant failure with approximately zero recall and more than 2.28 FP/image.
POP boxes occupy roughly four to six times less normalized area than
ForestPersonsIR val, but verified scene differences show that scale alone does
not explain the collapse.

Evaluated the Phase 14 RT-DETR-L train400 checkpoint on the unchanged SARD
pilot200 with its ForestPersons calibration threshold 0.26. AP/AP75/AR@100 was
0.0019/0.0005/0.1239, recall 0.0525 and FP/image 1.53. Its AR exceeds the
historical YOLO and LoRA-MVR rows, but LoRA-MVR remains stronger in AP, AP75,
recall, precision and FP rate. Historical AOS canonical integral18 results are
retained only as incompatible representation context.

Accepted online W&B runs are POP Frozen `4e89re7p`, POP LoRA `iks8tt2x` and
SARD RT-DETR `vqt34zgo`; no media or artifacts were uploaded. The evaluation
interface now includes GT without visibility in overall metrics while omitting
unsupported subgroup metrics. Focused tests passed 17/17 and the maintained
suite passed 517 tests with 3 skips. See
`docs/reports/phase15_remaining_datasets_generalization_2026-11-20.md` and
`docs/benchmarks/phase15_cross_dataset_generalization_20261121.json`.

## 2026-11-21 — Phase 16A Multi-View and Temporal Aggregation

Completed a bounded multi-view/temporal evidence study without model training,
checkpoint changes or DINO-WM. No new geometry-based multi-view experiment is
scientifically executable: AOS has calibrated overlapping flights but still
lacks raw-person/terrain/virtual-camera annotation linkage; ForestPersons has
no identities, timestamps or camera geometry; RGBTDronePerson pairs are
misregistered modalities rather than temporal frames; and WiSARD/NOMAD are not
locally available. Historical ForestPersons benchmark49 equal averaging
reduced AP75/recall from 0.3099/0.8706 to 0.0628/0.5882. Selective fusion
restored recall to 0.8824 but did not improve R20/R40 and reduced AP75 to
0.2758. The learned train112 gate recovered zero additional GT.

Implemented identity-free temporal score aggregation that never creates or
moves boxes. SARD clips1–3 calibrated 2/3/5-frame configurations; clips4–7
(110 frames, 275 GT) remained evaluation-only. The selected two-frame methods
recovered zero new GT. LoRA-MVR AP/AP75/recall changed
0.0086/0.0064/0.0982→0.0040/0.0035/0.0655 and lost nine matches; RT-DETR
changed 0.0013/0.00009/0.0182→0.00046/0.00004/0.0145 and lost one. Their
evaluation FP rates remained 1.98 and 1.73/frame despite calibration-budget
selection. YOLO stayed below budget but had zero recall.

Applied the predeclared SARD DINO configuration to independent POP scenes,
using F13–F16 only for threshold calibration and T1–T3 only for evaluation.
Frozen AP/AP75/recall changed 0.0122/0.0117/0.0495→
0.0108/0.0106/0.0397 while FP/frame rose 0.9289→4.2111; LoRA changed
0.0128/0.0130/0.0457→0.0121/0.0119/0.0451 while FP/frame rose
0.8411→3.5267. Temporal support increased, but persistent background false
positives were reinforced. POP/SARD have no visibility labels, so new R20/R40
claims are unavailable.

Aggregation added about 0.07/1.12/16.91 ms/frame for SARD
YOLO/LoRA/RT-DETR and 0.18–0.23 ms/frame for POP DINO predictions, excluding
detector inference. It used CPU only; diagnostic peak RSS was 291–375 MiB.
Accepted online W&B runs are SARD `1841p491` and POP `7kojztwn`, with zero
media/artifact uploads. See
`docs/reports/phase16a_multiview_temporal_aggregation_2026-11-21.md` and
`docs/benchmarks/phase16a_multiview_temporal_aggregation_20261121.json`.
The focused Phase 16A validation passed 52 tests, and the maintained suite
passed 525 tests with 3 skips.

## 2026-11-21 — Phase 16A.1 ForestPersons Multi-Scale TTA

Completed calibration200-locked scale/flip TTA on val600 without training or
checkpoint changes. Frozen/LoRA canonical AP/AP75 was 0.3533/0.2362 and
0.3652/0.2722. Three-scale WBF improved these to 0.3850/0.3150 and
0.3898/0.3025, with matched-IoU gains, but transferred to 0.5283/0.5533
FP/image. The only Frozen TTA row below 0.425 FP/image was six-view hard NMS,
which reduced AP/AP75/recall; no LoRA TTA row met the strict val ceiling.

YOLO11s canonical AP/AP75/recall/R20/R40 was
0.5546/0.5751/0.9119/0.7989/0.8824 at 0.4067 FP/image. Three-scale WBF reached
0.5815/0.6039/0.9292/0.8218/0.9235 at 0.4200 FP/image, recovering 19 and
losing 6 baseline GT. Soft-NMS reached AP75 0.6273 but exceeded the budget at
0.4933 FP/image. WBF latency was 1.742/1.756/0.0876 s per image for
Frozen/LoRA/YOLO, about 3.64x/3.59x/2.88x baseline.

Accepted online W&B runs are smoke `b2h9mgxk`, Frozen `smdpkub1`, LoRA
`zgldg88c` and YOLO11s `hn4hxpc1`; no media or artifacts were uploaded. No
holdout/test data, temporal association or genuine multi-view evidence was
used. See `docs/reports/phase16a1_forestpersons_multiscale_tta_2026-11-21.md`
and `docs/benchmarks/phase16a1_forestpersons_multiscale_tta_20261121.json`.
Focused validation passed 26 tests; the maintained suite passed 535 tests with
3 skips.

## 2026-11-25–26 — Phase 16A.2 Thermal Multi-Scale TTA

Completed calibration100-locked scale/flip TTA for the preserved ForestPersonsIR
train1000 Frozen and train3000 q/v-LoRA Full-MVR FCOS checkpoints, plus the RGB
train5000 YOLO11s zero-shot reference. On val600, Frozen/LoRA WBF changed
AP/AP75 from 0.5436/0.5623 and 0.5780/0.6095 to 0.5682/0.6331 and
0.6007/0.6738 at 0.2650/0.4167 FP/image. Calibration selected 1.25× Frozen and
six-view LoRA independently; no val/test result altered those choices.

On the historically examined sequence-disjoint test1376, Frozen 1.25×
regressed AP/AP75/recall from 0.3678/0.2813/0.8694 to
0.2654/0.1575/0.7590 and raised FP/image 0.4542→0.7195. LoRA six-view improved
AP/AP75/recall/R20 from 0.3769/0.3335/0.8662/0.9094 to
0.4146/0.3576/0.9068/0.9530, but FP/image rose 0.5756→0.7820. Sequence076
provided most LoRA recovery and most added FP. RGB-trained YOLO zero-shot also
improved ranking/recall with six views but reached 1.0327 FP/image.

Thermal DINO canonical predictions were more scale-consistent than the Phase
16A.1 RGB counterparts, and WBF gave meaningful val localization gains, but
configuration transfer and the 0.425 FP budget were not robust. Three-scale
WBF cost about 3.5× DINO latency and six-view TTA about 6.9×. Canonical
single-scale inference remains the reference. Accepted online W&B runs are
Frozen `7p723mj9`, LoRA `vo9g6fjd`, and YOLO `z50regid`, with zero
media/artifact uploads. See
`docs/reports/phase16a2_thermal_multiscale_tta_2026-11-25.md` and
`docs/benchmarks/phase16a2_thermal_multiscale_tta_20261125.json`.

## 2026-11-26 — Phase 16A.3 NOMAD Generalization

Verified the official CC BY 4.0 NOMAD release and acquired/hash-validated its
four annotation/metadata JSON files. The release contains 42,825 5472×3078 RGB
frames, 43,487 person boxes, 100 actors, five distances and ten visible-body
percentage bins. A deterministic annotation-only bounded protocol was frozen:
calibration200 uses Actors001/002 at Farm; evaluation800 uses eight different
actors across eight non-Farm location categories, with balanced distance and
near-balanced native visibility coverage.

Official Google Drive image acquisition is BLOCKED by its download quota: the
first selected image failed eight official requests, and no image was accepted.
No mirror, resized derivative, inference, target calibration or W&B run was
used. The benchmark is PREPARED/BLOCKED rather than completed; empty metrics
are unavailable, not zero. See
`docs/reports/phase16a3_nomad_generalization_2026-11-26.md`.

## 2026-11-26 — Phase 16A.4 Training-Time Hard Negative Mining

Completed the supervision and leakage gate without detector training. The
acquisition-isolated Phase 10D ForestBelongings training partition contains
325 images from two groups and 120 prepared review cases, but zero human review
decisions and therefore zero independently verified negative regions. The 60
confirmed Phase 10C false positives remain protected evaluation-only evidence
and were not reused for training or calibration.

Reused the saved canonical Frozen-MVR Phase 10D attributions rather than
running inference. At the fixed 0.59 source threshold, the eligible training
partition contains 315 candidates on 195 images: 5 released-person TP, 198
belonging overlaps requiring review and 112 ambiguous/other candidates. The
198 overlaps are clothes134, bag22, shoes21, hat16 and gloves5. Neither an
annotation overlap nor an unannotated region establishes a verified false
person detection, so all 310 non-TP candidates remain uncertain.

The predeclared minimum was 100 verified negatives; available count is zero.
Matched control, random-negative, mined-negative and category-balanced arms
were therefore not run. Metrics are unavailable rather than zero, and no W&B
run was created because no mining inference, training or evaluation occurred.
Focused validation passed 15 tests; the maintained suite passed 547 tests with
3 skips. See
`docs/reports/phase16a4_hard_negative_mining_2026-11-26.md` and
`docs/benchmarks/phase16a4_hard_negative_mining_20261126.json`.

## 2026-11-26 — Phase 16A.5 Cross-Dataset Domain Adaptation

Completed one bounded, single-seed ForestPersonsIR→POP adaptation pilot while
preserving the canonical DINOv3 ViT-S/16 + Full-MVR + FCOS architecture. RGB
ForestPersons→SARD remains BLOCKED because the only local official 200-image
SARD mountain set is already the historical evaluation pilot and provides no
independent target training partition.

For POP, deterministic nested train25/100/400 subsets were frozen across
F1–F12; only train100 was executed. Calibration200 uses F13/F14,
development200 F15/F16, and protected test900 T1–T3. There is no scene or exact
duplicate leakage. The test set remains historically exposed, not pristine.
The frozen-backbone head adaptation trained 923,622 parameters for two epochs,
50 optimizer steps and 200 image exposures. Training took 55.23 s and peaked
at 1.423 GiB MPS memory.

On POP test900, zero-shot→adapted AP/AP75/AR@100 changed
0.0122/0.0117/0.0339→0.1145/0.0338/0.2774. Calibration-selected recall rose
0.0538→0.4299, but FP/image remained unacceptable at 1.1756→1.1467; the 0.425
calibration budget also failed on development (0.650). Saved post-NMS IoU≥0.50
coverage rose 0.1011→0.7418 and IoU≥0.75 coverage 0.0207→0.1435. Tiny-person
recall (<32 px) remained only 0.035. POP has no visibility labels, so R20/R40
are unavailable.

Source retention showed substantial catastrophic forgetting: on the fixed
ForestPersonsIR test1376 protocol, AP/AP75/recall/R20 changed
0.3678/0.2813/0.8694/0.9463→0.2637/0.1784/0.7508/0.7416 and FP/image rose
0.4397→1.0378. Accepted online W&B runs are `16semk1p`, `pmtgyj9m`,
`0krt4kw5`, `syx5u8pr` and `7m4fcszc`; no media or artifacts were uploaded.
LoRA, mixed source-target training, target-only initialization, scale-aware
adaptation and alternative detectors remain unexecuted. See
`docs/reports/phase16a5_domain_adaptation_2026-11-26.md` and
`docs/benchmarks/phase16a5_domain_adaptation_20261126.json`. Focused validation
passed 37 tests; the maintained suite passed 555 tests with 3 skips.

## 2026-11-26 — Phase 16A.5.1 Mixed Source–Target Adaptation

Completed one bounded 1:1 ForestPersonsIR replay experiment from the original
source checkpoint. A deterministic replay100 spans all 12 eligible source
training sequences and excludes every source calibration/validation/test
sequence. Two epochs provided exactly 200 POP target and 200 source exposures;
gradient accumulation 8 preserved the target-only experiment's 50 optimizer
steps. Training took 115.80 s and peaked at 1.677 GiB MPS memory.

On POP test900, target-only→mixed AP/AP75/AR changed
0.1145/0.0338/0.2774→0.1193/0.0374/0.2807. Target-calibrated recall improved
0.4299→0.4495, but FP/image worsened 1.1467→1.2211. Tiny-person recall remained
0.035. On ForestPersonsIR test1376, mixed replay recovered source AP/AP75/recall
to 0.3710/0.3141/0.8681 versus original 0.3678/0.2813/0.8694 and target-only
0.2637/0.1784/0.7508. R20 recovered from 0.7416 to 0.9262, but FP/image was
0.5342 versus original 0.4397.

Calibration-only shared-threshold selection chose 0.61 and met both calibration
budgets, but transferred to 0.534 source and 0.469 target FP/image. Replay
therefore nearly eliminated catastrophic accuracy forgetting and slightly
improved target ranking, without restoring deployable FP control. Accepted W&B
runs are `0vdzsfv4`, `8tfxw0qo`, `ifsabst2`, `vzswluwe`, and `4fd7jffu`.
Focused validation passed 24 tests; the maintained suite passed 557 tests with
3 skips. See
`docs/reports/phase16a5_1_mixed_domain_adaptation_2026-11-26.md`.

