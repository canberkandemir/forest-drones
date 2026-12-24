# Manuscript Preparation Checklist — Pre-Stage 11.13 Gate

All items below are verified ready for drafting once the supervisor approves venue selection and optional promotion decisions. **No manuscript text drafted or submitted here.**

## A. Target Venues
- [ ] **Plan B (Primary): Elsevier *Engineering Applications of Artificial Intelligence (EAAI)*** — full ablation, 9 operational profiles, negative findings (`NEG-01..NEG-14`), 10–14 pp, 8–9 Tables + 10–11 Figures.
- [ ] **Plan A (Secondary): IEEE *Geoscience and Remote Sensing Letters (GRSL)*** — concise short letter, `≤ 5.0` pp, 3 Tables + 4 Figures (compact `Fig. 4b` 9-profile matrix).

## B. Data, Reproducibility & Artifact Integrity
- [x] `18` prior workbooks preserved byte-identically (verified SHA-256).
- [x] `165`-sheet cumulative workbook exported (`LogXY_Publication_Benchmark_Stage11_12I.xlsx`).
- [x] `16` fixed checkpoints verified via SHA-256 (`10` base/RGB + `6` `Arm 3` `O1–O6`).
- [x] Bibliographies preserved: `225` internship / `237` publication BibTeX entries.
- [x] All `6` Stage `11.12I` figures generated at 300 DPI, monochrome-safe, and visually inspected.
- [x] Live online W&B tracking confirmed (`orju0shv`, `online_ok`).

## C. Scientific Rigor & Mandatory Caveats
- [x] Separate datasets, split protocols, training sizes (`400` vs. `3,000` vs. `5,000`), and micro/macro averaging.
- [x] Evidence tiers explicitly label repeated dev-set exposure, `p_holm`, and exact sign-flip `p_exact` (`n=6` floor = `0.03125`).
- [x] Honest dual/tri-branch latency disclosed (`22.4` / `31.5` / `33.6` / `42.7` / `57.4` ms/view).
- [x] Unresolved domain shift (`POP ZS FP=0.61–4.57`, `AIResQ R50≤0.029`) explicitly disclosed.
- [x] Absence of real pixel-level silhouettes (`Tier 1 masks = 0`) explicitly disclosed.
- [x] Over-budget controls (`MR-28 P1a FP=0.4667`, `ViT-L Web FP=0.6333`, `CTRL AND`) labeled strictly as diagnostic/negative.

## D. Open Gates Owned by Supervisor (Stage 11.13)
- [ ] Approve final venue (**EAAI** vs. **GRSL**) and author list / CRediT roles.
- [ ] Decide whether `16C.7` stays sole primary winner or pairs with `11.12F E12a` / `11.12G E11a`.
- [ ] Authorize (or formally defer) single-shot blind evaluation on protected `TEST` splits (`test.json`, `test1376`, `AOS F0–F7/F9/F11`, `POP protected_test900`, `AIResQ`).
- [ ] Confirm public release scope (code, configs, hashes, anonymization check — zero local host-absolute paths).
