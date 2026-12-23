# Brief Scientific Update for Dr. Davide Baroli — Stage 11.1 Complete

**Date:** December 23, 2026
**Repository:** `https://github.com/canberkandemir/forest-drones` (`main @ 8cb3bec`, internship handover preserved untouched)

Hi Davide,

I completed **Stage 11.1** — a separate Publication Research Roadmap (`Stages 11.1–11.13`) and targeted scientific novelty audit anchored in our preserved `225`-entry bibliography (`+12` new verified entries = `237` total) without starting any new training, inference, or manuscript writing yet.

## 1. Key Findings from the Novelty Audit

1. **Your boundary-recovery hypothesis is our strongest novel angle — if tested non-circularly:**
   - In our verified real AOS `16`-view table (`Zenodo 4024677`), `DINOv3 ViT-S + Dino U-Net` with Otsu thermal pseudo-masks scored **`FROC25 = 0.9948 / R25 = 0.9750`**, whereas the **same architecture and images** trained with rectangular box masks scored only **`0.1719 / 0.1734`** (`YOLO11s: 0.4063`, `Frozen FCOS: 0.1979`, `LoRA FCOS: 0.0885`).
   - No published Dino U-Net paper for thermal UAV person detection or AOS appeared in accessible searches.
   - To avoid circular validation in **Stage 11.8**, we must evaluate **Boundary IoU** (CVPR 2021) on **synthetic GT silhouettes and/or a small manual silhouette audit** — never against Otsu pseudo-masks.

2. **`ViT-L SAT-493M` identity confirmed (+ essential `ViT-L Web` control):**
   - `"SAT-439M"` corresponds to official Meta checkpoint **`facebook/dinov3-vitl16-pretrain-sat493m`** (already cached locally; official normalization `[0.430, 0.411, 0.296] / [0.213, 0.156, 0.143]`). No official `SAT-493M` `ViT-S/16` or `ConvNeXt-Tiny` exists.
   - Because Phase 12 showed `SAT-493M` trailed `ViT-L Web` on RGB `ForestPersons` (`AP 0.0738` vs. `0.1736`), **Stage 11.3** adds a matched **`ViT-L Web`** arm alongside **`Stage 11.2` (`ViT-L SAT-493M + Dino U-Net`)** so any gain can be attributed cleanly to satellite pretraining rather than `14×` backbone size.

3. **Cross-modal contrastive distillation (`Stages 11.6–11.7`) requires an AOS-specific framing:**
   - General RGB→thermal cross-modal and contrastive KD are **already published** (Xu et al. CVPR 2017; Tian et al. CRD ICLR 2020; Liu et al. TCSVT 2021; Kim & An 2025 `arXiv:2511.01435`).
   - Our genuinely defensible angle is **distilling clean thermal representations into occluded AOS integral / multi-view representations** — beating *both* the non-distilled student and simple L2/cosine KD.

4. **Additional directions logged cleanly:**
   - **`RolnickLab/DINOvTree` (`arXiv:2603.23669`, Stage 11.4):** Joint tree height + species from centered RGB crowns — CPU code audit first due to modality/task shift.
   - **`ViT-S/16` vs. `ConvNeXt-Tiny` (Stage 11.5):** Official `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` (`~27.8M`, web only) gives a clean speed/inductive-bias ablation matched on `LVD-1689M`.
   - Separate supervisor streams (private website from our documented repo; `WAN 2.2` on `B200`) remain isolated outside Stage 11 benchmarks.

## 2. Three Quick Alignments Needed Before Stage 11.2 / 11.6

1. **Test 2 (`11.6–11.7`) exact spec:** Should the teacher see raw single-view thermal, `ForestPersonsIR`, or paired thermal integrals, and should the student see AOS integrals or multi-view stacks?
2. **Venue choice:** **IEEE GRSL** (5-page hard limit; `$0` if corresponding author holds GRSS membership, otherwise `$230/page` for pp. 4–5) suits one tight boundary + AOS finding; **Elsevier EAAI** (~5k–10k words) suits the full system + distillation + ablations.
3. **Approval:** Confirm to start **Stage 11.2 (`ViT-L SAT-493M + Dino U-Net`)** and whether we should run `Stage 11.3` (`ViT-L Web` control) together.
