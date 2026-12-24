# Stage 11.10 — Final Publication Benchmark and Model Selection Freeze

**Status:** `COMPLETED_AWAITING_APPROVAL` (pure CPU consolidation & freeze; zero new training, zero new inference, zero protected `TEST` split access, zero LaTeX manuscript drafting).
**Online W&B Freeze Run:** [`jf1sryv3`](https://forge.coreweave.com/wandb/canberkandemir23-politecnico-di-torino/logxy/runs/jf1sryv3) (`15` systems frozen, `16` claims audited: `7` Confirmed Core · `5` Complementary/Trade-Off · `4` Downgraded/Unsupported).
**Cumulative Workbook:** `LogXY_Publication_Benchmark_Stage11_10.xlsx` (**`87` sheets**, `SHA-256: ea3357df7c428ef1eccb3419f67129a5b6398ddcd18631d285a98dcdbfb519e8`; all **9** prior workbooks preserved byte-identically).

---

## 1. Frozen Model Selection Decision

1. **Primary Frozen AOS / Zero-Shot Pareto Winner:**
   - **`DINOv3 ViT-S/16 Web + Dino U-Net (16C.7, min_area = 64)`** (`2,924,281` trainable params; checkpoint `2fede9b9...`; `23.64 ms/img` IR, `33.64 ms/img` AOS).
   - **Real AOS `MR-25` (`O1–O6` + empty `F8/F10`):** `FROC25@0.425 = 0.9948`, `LOSO R25 = 0.9844` (`matched_a64`) / `0.9750` (ref), `LOSO FP25 = 0.3333` (`≤ 0.425`), `empty_FP = 0.0000`, `AP50 = 0.3143` (vs. historical `YOLO11s`: `0.4063 / 0.3777 / 0.5667`).
   - **ForestPersonsIR `val600` (`matched_a64`):** `R50 = 0.9550`, `FP50 = 0.3067`, `F1@50 = 0.8445`, `AP50 = 0.9237`, `AP75 = 0.7938`.
   - **Calibration robustness:** `P(min_area = 64) = 94.5%` on `cal100` (`B_cal = 200`); `P(< 64) = 0.0%`.

2. **Complementary / Domain-Specialized References (NOT replacing primary winner):**
   - **`ViT-L SAT-493M (Stage 11.2)`:** Best in-domain IR recall (`R50 = 0.9733`, `R20 = 1.0000`, `FP50 = 0.2900`, `AP75 = 0.8195`) and AOS `AP50 = 0.3487` (`a64`); satellite pretraining beats `ViT-L Web` on IR (`+0.0433 R50, p_holm = 0.0096`) and POP recal (`+0.0607, p_holm = 0.0032`), but is **`4.6×` slower** (`108.6 ms/img` IR) and **NS vs. `ViT-S`** on AOS scenes (`p_holm = 0.224`).
   - **`ConvNeXt-Tiny Web (Stage 11.5)`:** Fastest CNN backbone (**`1.41×`** faster training, **`1.70×`** faster AOS inference: `19.83 vs. 33.64 ms/img`), highest IR `AP75 = 0.8265`, and strong AOS `R25 = 0.9688` (`FP25 = 0.3667`), **with caveat:** AOS `AP50` drops to `0.1141` and 3-seed IR `F1@50 SD = 0.0895` (`0.7085–0.8760`).
   - **`DINOvTree-B QT (Stage 11.4)`:** Useful **RGB forest FP-control** side-result (`ForestPersons RGB eval200`: `FP50 0.345 → 0.225, p = 0.000`, `AP50 +16.59 pp` to `0.6369`). **Null on IR `val600` & AOS** (`ΔR50 = 0.0000, p_holm = 1.000`), and exceeds AOS FP budget (`0.5000 > 0.425`).
   - **Cross-Representation Distillation (`Arm 1` Feature KD & `Arm 2` Contrastive KD, Stages 11.6–11.7):** Lifts **synthetic Tier 2 `vis_BIoU`** (`0.2033 / 0.1933` vs. `Arm 0: 0.1621, p_holm = 0.0035`) and cuts warm-glare FPs (`125 → 76/66`), **but trades real IR recall** (`−0.0233 / −0.0333, p_holm = 0.015 / 0.010`), **fragments IR bodies** (`17 / 26` GTs vs. `8–11`), and **hurts POP ZS recall** (`−0.0725 / −0.0679, p_holm = 0.0032`).
   - **Multimodal Fusion References (`MR-28`):** **`F-P2b Max-Recall`** stays within budget (`R25 = 0.9883, AP50 = 0.5558, FP25 = 0.3333, empty_FP = 0.0000`); **`F-P1a Max-Loc`** (`AP50 = 0.9080, FROC50 = 0.8542`) **is explicitly flagged over the `0.425` FP budget (`FP25 = 0.4667`).**

3. **Full machine-readable matrix:** [`final_benchmark_matrix.csv`](stage_11_10/final_benchmark_matrix.csv) (`15` systems = `10` Stage 11 models + `3` historical thermal baselines + `2` MR-28 multimodal references).

---

## 2. Holm–Bonferroni Claim-Evidence Audit (`n = 16`)

Complete machine-readable ledger: [`claim_evidence_audit.csv`](stage_11_10/claim_evidence_audit.csv).

- **Confirmed Core (`C01–C07`, `7` claims):**
  - `C01`: Pseudo-mask beats Box-mask on AOS `MR-25` (`ΔR25 = +0.5752, p_exact = 0.03125, p_holm = 0.0032`, `6/6` scenes).
  - `C02`: Pseudo-mask cuts IR `FP50` (`−0.2333, p_holm = 0.0096`) and lifts `AP75` (`0.7938 vs. 0.1059`).
  - `C03`: Pseudo-mask recovers **synthetic** human silhouettes (Tier 2 non-circular `vis_BIoU +0.1526, p_holm = 0.0035, HD95 6.39 vs. 16.21 px`).
  - `C04`: Fixed `min_area = 64` eliminates `cal100` HPO instability (`Arm 0 AOS a64 R25 = 0.9705 ± 0.0080, CV = 0.82%`; `P(<64) = 59–68%` for unstable arms).
  - `C05`: Canonical `MR-25` consensus yields `FROC25 = 0.9948, LOSO R25 = 0.9750, empty_FP = 0.0000` on static AOS scenes (vs. `YOLO11s 0.4063`).
  - `C06`: `SAT-493M` rescues `ViT-L` over Web on IR `val600` (`+0.0433 R50, p_holm = 0.0096`) and POP recal (`+0.0607, p_holm = 0.0032`).
  - `C07`: `84–95%` of synthetic MV misses are oracle blind spots; hot `310 K` background collapses thermal (`R25 = 0.000`).
- **Complementary / Trade-Off (`C08–C12`, `5` claims):** `ConvNeXt-Tiny` speed/`AP75` (`C08`), `DINOvTree-B` RGB FP reduction (`C09`), KD synthetic `vis_BIoU` vs. IR fragmentation trade-off (`C10`), `MR-28` `F-P2b` vs. over-budget `F-P1a` (`C11`), and empty AOS raw clutter being `97–100%` warm sunlit hotspots (`C12`).
- **Explicitly Downgraded / Unsupported — EXCLUDE AS CLAIMS (`C13–C16`, `4` claims):**
  - **`C13` — Single-seed `±0.02` F1 gaps on IR `val600`:** Indistinguishable from random seed variance (`Arm 0 SD = 0.0443`; `ConvNeXt-T SD = 0.0895`, range `0.7085–0.8760`).
  - **`C14` — Real-world pixel-level human silhouette accuracy:** Tier 1 audited **zero** real human pixel masks locally across `IR val600`, `RGB val`, or `AOS 4024677` (`ISIC 2016` excluded as non-person dermoscopy).
  - **`C15` — `Arm 2 > Arm 1 / 16C.7` significantly on AOS `n = 6` scenes after Holm:** `Arm 2 − Arm 1` `ΔR25 = −0.0391` (`p_exact = 0.50, p_holm = 0.819`); `Arm 2 − Arm 0` `ΔR25 = −0.0752` (`p_exact = 0.25, p_holm = 0.224`); `ViT-L SAT − ViT-S` `p_holm = 0.224`. At `n = 6`, the exact mathematical minimum two-sided sign-flip p-value is `2/2⁶ = 0.03125`.
  - **`C16` — Generalized out-of-domain robustness on `POP dev200`:** Zero-shot `R50 = 0.12–0.23`, `FP50 = 0.645–2.940` (dominated by flight `F16`); `ViT-S Box` outperformed `ViT-S Pseudo` (`+0.0650, p_holm = 0.0032`); **`9/10` models violated `0.425 FP/img` even after `POP cal200` recalibration**; historical locked `AIResQ` transfer remained `R50 ≤ 0.0288`.

---

## 3. Concrete Publication Blueprints: Plan A (GRSL) vs. Plan B (EAAI)

Complete figure/table mapping: [`grsl_eaai_figure_table_map.csv`](stage_11_10/grsl_eaai_figure_table_map.csv).

### Plan A — *IEEE Geoscience and Remote Sensing Letters (GRSL)* (Hard Max: **5.0 pages**, `IEEEtran.cls`)
- **Single-sentence narrative:** *Pseudo-mask dense decoding over frozen DINOv3 + fixed `min_area = 64` consensus achieves near-ceiling static through-foliage thermal recall (`0.9948 FROC25`, `0.0000 empty FP`), while rigorous Holm–Bonferroni, 3-seed, and POP/AIResQ audits define exact statistical and domain-shift boundaries.*
- **Page budget (`5.00 pp` exact):**
  - **p. 1 (`0.85 pp`):** Title, abstract, keywords, Sec. I Introduction & Contributions (`C01–C06`, non-claims stated upfront).
  - **p. 2 (`0.95 pp`):** Sec. II Method (Dino U-Net pseudo-mask, `min_area = 64`, MR-25 geometric consensus, Holm/exact sign-flip protocol) + **Fig. 1** (`0.35 pp`: supervision & boundary contrast).
  - **p. 3 (`1.00 pp`):** Sec. III Experiments & Results + **Table I** (`0.35 pp`: frozen matrix) + **Fig. 2** (`0.35 pp`: paired bootstrap forest plot, raw vs. Holm).
  - **p. 4 (`1.00 pp`):** Sec. IV Calibration Stability, Pretraining & Domain-Shift Limits + **Table II** (`0.30 pp`: Holm + 3-seed) + **Fig. 3** (`0.30 pp`: `cal100` HPO stability) + **Table III** (`0.20 pp`: POP & locked AIResQ limits).
  - **p. 5 (`1.20 pp`, text+refs):** **Fig. 4** (`0.25 pp`: Pareto landscape) + Sec. V Limitations & Conclusion (`0.35 pp`) + References (~`20–25` IEEE refs, `0.60 pp`).
- **Fee check (Stage 11.11 Gate):** **`$0`** if corresponding author holds active **IEEE GRSS membership** at submission; otherwise **`$460` mandatory** (`$230/page` for pp. 4–5).

### Plan B — *Elsevier Engineering Applications of Artificial Intelligence (EAAI)* (Target: **10–14 pages**, *Your Paper Your Way*)
- **Full narrative:** Complete AI + engineering system study spanning backbone scale/pretraining (`ViT-S`, `ViT-L Web/SAT`, `ConvNeXt-Tiny`, `DINOvTree-B`), cross-representation distillation (`Arm 0/1/1b/2/2b` + FN collision guard), 3-tier non-circular boundary & occlusion analysis, `MR-28` multimodal fusion trade-offs (flagging `F-P1a` over-budget), Holm–Bonferroni + 3-seed stability, `POP`/`AIResQ` negative transfer, and **all downgraded/null results (`C13–C16`)**.
- **Section & Asset Budget:**
  - Sec. 1 Introduction & Sec. 2 Related Work (`237`-entry bibliography audit).
  - Sec. 3 Methodology & Protocols (**Fig. 1**: unified architecture diagram).
  - Sec. 4.1 Overall Benchmark & 4-Factor Ablation (**Table 1**, **Fig. 2** waterfall).
  - Sec. 4.2 Backbone Scale vs. Satellite Pretraining vs. CNN Efficiency (**Table 2**, **Fig. 3** forest plot).
  - Sec. 4.3 `DINOvTree-B` RGB Transfer vs. IR/AOS Null Control (**Table 3**).
  - Sec. 4.4 Cross-Representation Distillation & Stability (**Table 4**, **Fig. 4** 3-seed + `cal100` HPO).
  - Sec. 4.5 3-Tier Boundary, Occlusion & Clutter Analysis (**Table 5**, **Fig. 5** syn occ curves, **Fig. 6** IR fragmentation & empty hotspots).
  - Sec. 4.6 Cross-Dataset Shift & Sequence Variance (**Fig. 7** POP & IR seq/AOS scene).
  - Sec. 5 Claim-Evidence Audit, Limitations & Operational Guidance (**Table 6**, **Fig. 8** frozen matrix & verdict map) + Sec. 6 Conclusion.
- **Required submission extras:** Highlights (`3–5` bullets, `≤85` chars), Graphical Abstract, CRediT Author Statement, Data Availability Statement.

**Recommendation for Stage 11.11 Gate:** **Plan B (Elsevier EAAI)** best preserves the full negative-results, statistical-ablation, and engineering rigor (`C01–C16`) without stripping controls or paying `$460` non-GRSS page charges; **Plan A (IEEE GRSL)** remains viable for a tight `C01–C06` letter if GRSS membership is confirmed.

---

## 4. Workbook Preservation Ledger & Stop Gate

All **9 prior workbooks** verified byte-identically before and after creating the **`87`-sheet `Stage 11.10` workbook** (`ea3357df...`):
- `116-sheet` (`0d78e120...`) · `Stage 11.2` (`8d1543c8...`) · `Stage 11.3` (`e1de0e68...`) · `Stage 11.4` (`a23421c9...`) · `Stage 11.5` (`2bc6cadc...`) · `Stage 11.6` (`e161d9c8...`) · `Stage 11.7` (`8616a8e1...`) · `Stage 11.8` (`f76dd23a...`) · `Stage 11.9` (`26872f5c...`).
- Both bibliographies (`docs/literature/references.bib`: `225`, `docs/publication/references.bib`: `237`) remain untouched.
- Protected `TEST` splits (`test1376`, `AOS F0–F7/F9/F11`, `POP protected_test900.json`, `AIResQ_Benchmark.zip`) remain **strictly locked**.

**STOPPED awaiting explicit researcher approval before Stage 11.11 (Target Venue Selection & LaTeX Preparation).**
