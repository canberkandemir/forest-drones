# Publication Research Roadmap (Stages 11.1–11.13)

Post-internship publication extension initiated on December 23, 2026 following the conversation between Canberk Kandemir and Dr. Davide Baroli. This roadmap is **strictly separate** from the completed and preserved internship handover (`Stages 1–10.12`, anchored at `main @ 8cb3bec` and [`MASTER_RESEARCH_ROADMAP_2026-12-10.md`](../planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md)).

> **Stage 11.12 & 11.12A–11.12I Status:** Stages `11.12` and **`11.12A`–`11.12I`** are **`COMPLETED_AWAITING_APPROVAL`** (final consolidation: [11.12I report](stage_11_12i_final_closure_report.md), W&B `orju0shv`, `165`-sheet workbook `14ea8284...`, `39` systems across `10` families, `9` profiles, `NEG-01..NEG-14`; [updated brief](stage_11_11/davide_results_brief.md), `C01–C34` = `15/15/4`). Prior stage reports: [11.12A](stage_11_12a_dinovtree_multiview_fusion_report.md) · [11.12B](stage_11_12b_convnext_vits_fusion_report.md) · [11.12C](stage_11_12c_vitl_sat_vits_ensemble_report.md) · [11.12D](stage_11_12d_sat_cross_modal_distill_report.md) · [11.12E](stage_11_12e_final_model_selection_report.md) · [11.12F](stage_11_12f_vits_sat_distill_fusion_report.md) · [11.12G](stage_11_12g_sat_rgb_lora_fusion_report.md) · [11.12H](stage_11_12h_sat_convnext_fusion_report.md). Stage **`11.13`** remains **`PLANNED` (submission pending final review)**. Stages `11.1`–`11.11` are `COMPLETED`. Zero lock breach; frozen winner (`vits16_pseudo_16c7, a64`) unchanged. Plan B (Elsevier EAAI) primary, Plan A (IEEE GRSL) secondary. Pending external-only items (`ViT-7B SAT-493M`, optional 5-seed RTX ConvNeXt, Davide's custom `"layer up"` arch) isolated as `pending_gpu_check`.

> [!IMPORTANT]
> **Independent Execution & Ownership Policy (Updated Dec 23, 2026):** All publication research stages (`11.2–11.10`), including **Cross-Modal Teacher–Student Self-Distillation (`11.6`)** and **Contrastive Distillation Loss (`11.7`)**, are designed, implemented, calibrated, and executed **independently** on local Apple M4 MPS hardware or portable Linux/CUDA scripts. Any architecture code, specification review, or GPU access offered by Dr. Davide Baroli is treated as **optional support/acceleration**, never as a blocking dependency.

---

## 1. Governance & Provenance Boundaries

To avoid conflating explicit supervisor requests with internal scientific controls, every stage carries an explicit `track_category` in [`publication_research_roadmap.csv`](publication_research_roadmap.csv) and links to [`supervisor_recommendations.csv`](supervisor_recommendations.csv):

- **Principal supervisor-requested experiments (`"2 test . then editing"`):**
  - **Stage 11.2** — DINOv3 `ViT-L/16 SAT-493M` (`facebook/dinov3-vitl16-pretrain-sat493m`, resolving the `"SAT-439M"` typo) + `DinoUNetInspired` on thermal / AOS.
  - **Stages 11.6–11.7** — Cross-Modal Teacher–Student Self-Distillation (`Thermal → AOS`) with Contrastive Distillation Loss.
- **Additional supervisor-suggested investigations:**
  - **Stage 11.4** — `RolnickLab/DINOvTree` (`arXiv:2603.23669`) architecture & transfer-learning audit.
  - **Stage 11.5** — `ViT-S/16` vs. `ConvNeXt-Tiny` (`facebook/dinov3-convnext-tiny-pretrain-lvd1689m`).
- **Scientific control & publication-readiness recommendations:**
  - **Stage 11.3** — 3-arm factorial control (`ViT-S/16 Web` vs. `ViT-L/16 Web` vs. `ViT-L/16 SAT-493M`) to separate scale from satellite pretraining.
  - **Stage 11.8** — Non-circular boundary recovery & occlusion analysis (strictly prohibiting Otsu pseudo-masks as independent boundary ground truth).
  - **Stages 11.9–11.13** — Nested independent validation, statistical ablations, final model selection, **IEEE GRSL** (Plan A) vs. **Elsevier EAAI** (Plan B) preparation, writing, supervisor review, and submission.
- **Separate supervisor-owned workstreams (outside Stage 11 experimental track):**
  - Private research website built from the existing documented repository (`README.md`, `docs/showcase/`, `assets/showcase/`).
  - `WAN 2.2` on NVIDIA `B200` (purpose and integration requirements unspecified).

---

## 2. Ordered Stage Table (11.1–11.13)

| Stage | Title | Category | Owner | Status |
|---|---|---|---|---|
| **11.1** | Literature Review and Scientific Novelty Audit | Foundation audit | Canberk (review: Davide) | **COMPLETED** |
| **11.2** | DINOv3 ViT-L SAT-493M + Dino U-Net | **Principal supervisor request (Test 1)** | Canberk (optional GPU/review: Davide) | **COMPLETED** |
| **11.3** | ViT-S vs. ViT-L Web vs. ViT-L Satellite | Scientific control | Canberk (optional GPU/review: Davide) | **COMPLETED** |
| **11.4** | DINOvTree Architecture & Transfer Investigation | Additional supervisor investigation | Canberk (optional review: Davide) | **COMPLETED** |
| **11.5** | ViT vs. ConvNeXt-Tiny | Additional supervisor investigation | Canberk (optional GPU/review: Davide) | **COMPLETED** |
| **11.6** | Cross-Modal Teacher–Student Self-Distillation | **Principal supervisor request (Test 2)** | Canberk (optional code/GPU: Davide) | **COMPLETED** |
| **11.7** | Contrastive Distillation Loss | **Principal supervisor request (Test 2)** | Canberk (optional code/GPU: Davide) | **COMPLETED** |
| **11.8** | Boundary Detection and Occlusion Analysis | Scientific control | Canberk | **COMPLETED** |
| **11.9** | Independent Validation and Statistical Ablation | Scientific control | Canberk (optional review: Davide) | **COMPLETED** |
| **11.10** | Final Publication Benchmark and Model Selection | Publication assembly | Canberk & Davide | **COMPLETED** |
| **11.11** | IEEE GRSL and Elsevier EAAI Publication Preparation | Publication workflow | Canberk & Davide | **COMPLETED** |
| **11.12** | Manuscript Writing and Supervisor Review | Publication workflow | Canberk & Davide | **COMPLETED · AWAITING APPROVAL** |
| **11.12A** | DINOvTree-Assisted RGB–Thermal Geometric Fusion | Controlled architecture combination (authorized) | Canberk (review: Davide) | **COMPLETED · AWAITING APPROVAL** |
| **11.12B** | ConvNeXt-Tiny + ViT-S Complementary Fusion | Controlled architecture combination (authorized) | Canberk (review: Davide) | **COMPLETED · AWAITING APPROVAL** |
| **11.12C** | ViT-L SAT-493M + ViT-S Thermal Ensemble | Controlled architecture combination (authorized) | Canberk (review: Davide) | **COMPLETED · AWAITING APPROVAL** |
| **11.12D** | ViT-L SAT-493M + Cross-Modal Distillation | Controlled architecture combination (authorized) | Canberk (review: Davide) | **COMPLETED · AWAITING APPROVAL** |
| **11.12E** | Combined Architecture Benchmark and Final Selection | Controlled architecture combination (completed) | Canberk & Davide | **COMPLETED · AWAITING APPROVAL** |
| **11.12F** | Original ViT-S + SAT-Distilled ViT-S Fusion | Controlled architecture combination (authorized) | Canberk (review: Davide) | **COMPLETED · AWAITING APPROVAL** |
| **11.12G** | SAT-Distilled ViT-S + RGB LoRA FCOS Fusion | Controlled architecture combination (authorized) | Canberk (review: Davide) | **COMPLETED · AWAITING APPROVAL** |
| **11.12H** | SAT-Distilled ViT-S + ConvNeXt-Tiny Fusion | Controlled architecture combination (authorized) | Canberk (review: Davide) | **COMPLETED · AWAITING APPROVAL** |
| **11.12I** | Final Benchmark and Architecture Update | Controlled architecture combination (completed) | Canberk & Davide | **COMPLETED · AWAITING APPROVAL** |
| **11.13** | Submission and Peer Review | Publication workflow | Canberk & Davide | PLANNED (pending final review) |

Full machine-readable metadata and Go/No-Go gates reside in [`publication_research_roadmap.csv`](publication_research_roadmap.csv) and [`publication_experiment_plan.csv`](publication_experiment_plan.csv).

---

## 3. Controlled Architecture-Combination Track (`11.12A–11.12E`) & Mandatory Completion Protocol

Controlled follow-on investigations testing whether complementary strengths of the supervisor-recommended architectures improve the frozen thermal winner (`DINOv3 ViT-S/16 Web + Dino U-Net, 16C.7, min_area=64`) without replacing it prior to review:

- **11.12A — DINOvTree-Assisted RGB–Thermal Geometric Fusion (`COMPLETED · AWAITING APPROVAL`, current authorized investigation):** Evaluated `DINOvTree-B QT` as an RGB detector and FP-reduction module alongside frozen `ViT-S/16` MR-25 thermal consensus ([report](stage_11_12a_dinovtree_multiview_fusion_report.md), W&B `pjph63cd`, 94-sheet workbook; `frozen_winner_changed=false`).
- **11.12B — ConvNeXt-Tiny + ViT-S Complementary Fusion (`COMPLETED · AWAITING APPROVAL`):** Evaluated 10 zero-retraining fusion configs (`E1–E10 CTRL`) on `IR val600`, `AOS 40-vp`, and `POP dev200` ([report](stage_11_12b_convnext_vits_fusion_report.md), W&B `lajp2xp0`, 102-sheet workbook; `E6a/E6b` cuts IR `FP50` `0.3067→0.2200, p_holm=0.0032` & raises `AP75` `0.7938→0.8344`, no AOS improvement over frozen `ViT-S`; `frozen_winner_changed=false`).
- **11.12C — ViT-L SAT-493M + ViT-S Thermal Ensemble (`COMPLETED · AWAITING APPROVAL`):** Evaluated 10 zero-retraining ensemble strategies with mandatory `ViT-L Web` control ([report](stage_11_12c_vitl_sat_vits_ensemble_report.md), W&B `t60v6wbb`, 111-sheet workbook; `E4a WBF SAT` beats both `ViT-S` & `Web Ctrl` on IR `val600`, `E8c Prob-Max SAT` reaches AOS `AP50=0.5007` at `R25m=0.9531`, `E10a SelAct` cuts AOS latency `1.75×`; `frozen_winner_changed=false`).
- **11.12D — ViT-L SAT-493M + Cross-Modal Distillation (`COMPLETED · AWAITING APPROVAL`):** Training-only `CrossDimDistillationBridge` (`620,000` params, `0` inference overhead) distilling `ViT-L SAT-493M` vs `ViT-L Web` control into `ViT-S` (`6`-fold zero-leakage LOSO, `30` checkpoints, [report](stage_11_12d_sat_cross_modal_distill_report.md), W&B `fyb19zjq`/`1r8c83fa`, 121-sheet workbook; `Arm 3` reaches AOS `AP50=0.6111` [6/6, `p_exact=0.03125, p_holm=0.0012–0.0016`], `empty_FP=0.0000`, IR `R50=0.9617, frag=8`, while trailing `16C.7` on AOS `R25` `0.9375 vs 0.9844`; `frozen_winner_changed=false`).
- **11.12E — Combined Architecture Benchmark and Final Selection (`COMPLETED · AWAITING APPROVAL`):** CPU-only consolidation across all `7` families (`23` systems, `8` operational profiles, `61` Holm contrasts, `10` negative results `NEG-01..NEG-10`, [report](stage_11_12e_final_model_selection_report.md), W&B `pyj4xjr2`, `129`-sheet workbook `920f11bb...`; `frozen_winner_changed=false`, optional promotion candidates documented).
- **11.12F — Original ViT-S + SAT-Distilled ViT-S Fusion (`COMPLETED · AWAITING APPROVAL`):** Controlled zero-retraining recall–localization fusion (`E1–E12`, strict OOF Arm 3 folds, [report](stage_11_12f_vits_sat_distill_fusion_report.md), W&B `m1prrpjx`, `138`-sheet workbook `a4c66a23...`). Principal hypothesis `E12a [MV→Ref]` nested LOSO preserves exact AOS `R25m=0.9844` (`0/0` TPs), lifts `R50` `0.5513→0.7522` & `AP50` `0.3143→0.5773` (`p_holm=0.0044`, `FP25=0.3333, emp=0.0000`) at `+40.5%` shared-backbone overhead (`31.45 ms`); `frozen_winner_changed=false`.
- **11.12G — SAT-Distilled ViT-S + RGB LoRA FCOS Fusion (`COMPLETED · AWAITING APPROVAL`):** Controlled zero-retraining multimodal study (`E1–E11`, strict OOF Arm 3 on `Zenodo 4024677` & separate `6382373` Slice A, [report](stage_11_12g_sat_rgb_lora_fusion_report.md), W&B `nvznbekn`, `147`-sheet workbook `7a999369...`). `E11a [E12a+LoRA R]` hits `R25m=0.9844, AP50=0.7126, FP25=0.3667, emp=0.0` (`+0.1568` vs `MR-28 E3, p_holm=0.0016`); `E9a [P1 F→MV]` hits `AP50=0.8630, AP75=0.1427, FP25=0.4000, R25m=0.9479`; `frozen_winner_changed=false`.
- **11.12H — SAT-Distilled ViT-S + ConvNeXt-Tiny Fusion (`COMPLETED · AWAITING APPROVAL`):** Controlled zero-retraining heterogeneous CNN–ViT fusion (`E1–E12`, strict OOF Arm 3 on AOS & rep `O6` on IR/POP, [report](stage_11_12h_sat_convnext_fusion_report.md), W&B `5a8skocq`, `156`-sheet workbook `8e758bff...`). IR `E3 50/50` cuts `Arm 3` `FP50` `0.3800→0.2833 (p_holm=0.0028, AP75=0.8443)`, `E4 (w=0.80)` holds `R50=0.9617, AP75=0.8480` at `FP50=0.3083`, `E3` beats `11.12B E2` on `POP ZS` (`+2.54 pp R50, −0.250 FP50, p_holm=0.0012`); however `11.12B E2` stays cleaner on IR `FP50` (`0.2200`), ConvNeXt lowers AOS `AP50` (`0.6111→0.30–0.41, p_holm=0.0024`), and heterogeneous dual latency is `+85.9%` (`42.70 ms`, no sharing); `frozen_winner_changed=false`.
- **11.12I — Final Benchmark and Architecture Update (`COMPLETED · AWAITING APPROVAL`):** Pure CPU-only final consolidation (`4.66 s`, zero retrain/infer, [report](stage_11_12i_final_closure_report.md), W&B `orju0shv`, `165`-sheet workbook `14ea8284...`) uniting `39` systems across `10` families (`11.1–11.12H`), `9` within-budget profiles, `3` Pareto frontiers (`10` pts), `16` curated Holm/exact contrasts, `NEG-01..NEG-14`, `18` workbooks, `16` checkpoints, bibs `225/237`, and `6` monochrome-safe 300-DPI PNGs (`frozen_winner_changed=false`; accompanied by the standalone 4-page monochrome tables-and-architectures LaTeX PDF summary record in [final_summary/README.md](final_summary/README.md); stopped before **Stage 11.13**).

**Mandatory Research Completion Requirements (all `11.12A–11.12I` runs):**
1. **Tracking & caching:** Live online W&B tracking (aggregate metrics, tables, native charts only); reuse existing fixed checkpoints and caches with SHA-256 verification; preserve exact FP32 thermal probability maps.
2. **Protocol & metrics:** Scene-disjoint calibration and evaluation; report `AP, AP25, AP50, AP75, Recall25, Recall50, Precision, F1, FROC25, FROC50, FP/image, empty FP`, plus applicable scene/visibility breakdowns.
3. **Budget & statistics:** Evaluate against the common `0.425 FP/image` reference budget while reporting actual operating-point FP rates separately; apply paired statistical comparisons (bootstrap + exact sign-flip for `n ≤ 12` + Holm–Bonferroni).
4. **Integrity & deliverables:** Preserve unsuccessful/inconclusive results; never fabricate missing metrics; keep `test1376`, `ForestPersons test.json`, AOS `F0–F7/F9/F11`, `POP protected_test900.json`, and `AIResQ_Benchmark.zip` strictly locked; preserve frozen winner until explicit promotion approval; deliver technical report, structured CSV/JSON benchmarks, updated cumulative publication workbook, comparative figures/visualizations, architecture diagrams, limitations/negative results, regression tests, W&B links, updated `PROGRESS.md`/roadmap/registry/claim matrix, and verified green GitHub Actions CI. **Do not start any stage automatically — stop after each authorized stage for approval.**

---

## 4. Preserved Baseline Evidence & Non-Negotiable Rules

1. **Completed Internship Handover Untouched:** All Stage 1–10.12 artifacts, the **116-sheet workbook** (`LogXY_Benchmark_20261213_selection.xlsx`, `SHA-256: 0d78e120...`), the frozen `225`-entry bibliography ([`docs/literature/references.bib`](../literature/references.bib)), and all `367` live W&B runs remain unmodified.
2. **Verified Real AOS Reference Baselines** ([`mr28_unimodal_baselines.csv`](../benchmarks/mr28_multiview_multimodal_20261213/mr28_unimodal_baselines.csv)):
   - `DINOv3 ViT-S + Dino U-Net` (`dino_unet_pseudo_16c7`): `FROC25 = 0.9948`, `LOSO R25 = 0.9750`, `FP25 = 0.3333`, `empty FP = 0.0000`.
   - `DINOv3 ViT-S + Dino U-Net` (`dino_unet_box_16c7`, same architecture/images, box masks): `FROC25 = 0.1719`, `LOSO R25 = 0.1734`, `FP25 = 0.5000`.
   - `YOLO11s`: `FROC25 = 0.4063`, `LOSO R25 = 0.3777`; `Frozen Full-MVR FCOS`: `0.1979 / 0.1339`; `LoRA Full-MVR FCOS`: `0.0885 / 0.1049`.
   - Fusion profiles: Single thermal `R25 0.8352` → Consensus `0.9750` (`FP 0.3333`) → Consensus + RGB rescue `0.9883` (`FP 0.3333`) → RGB refinement + consensus `AP50 0.9080` (`FP 0.4667`, **exceeds `0.425` budget**).
3. **Scope & Anti-Circularity Guardrails:**
   - Protected test sets (`AOS F0–F7/F9/F11`, `POP protected_test900`, `IR test1376` unopened arms) stay strictly locked until explicitly authorized in Stage 11.9.
   - Do **not** assume exact RTX models, VRAM, or direct access to Davide's GPUs.
   - **Never** treat Otsu thermal pseudo-masks as independent ground truth for boundary recovery evaluation in Stage 11.8.
   - Mandatory online W&B tracking and SHA-256 verification remain enforced for every future experiment.

---

## 5. Stage 11.1 Deliverable Index

- [`PUBLICATION_RESEARCH_ROADMAP.md`](PUBLICATION_RESEARCH_ROADMAP.md) & [`publication_research_roadmap.csv`](publication_research_roadmap.csv)
- [`publication_literature_audit.md`](publication_literature_audit.md) & [`literature_search_log.csv`](literature_search_log.csv)
- [`publication_novelty_matrix.csv`](publication_novelty_matrix.csv) & [`closest_publication_comparison.csv`](closest_publication_comparison.csv)
- [`supervisor_recommendations.csv`](supervisor_recommendations.csv) & [`publication_experiment_plan.csv`](publication_experiment_plan.csv)
- [`journal_comparison.md`](journal_comparison.md) (Plan A: IEEE GRSL vs. Plan B: Elsevier EAAI)
- [`references.bib`](references.bib) (`237` entries = `225` preserved + `12` new) & [`publication_references_delta.csv`](publication_references_delta.csv)
- [`DAVIDE_SCIENTIFIC_BRIEF.md`](DAVIDE_SCIENTIFIC_BRIEF.md) & [`stage_11_1_summary.json`](stage_11_1_summary.json)
