# Stage 11.7 — Pre-Implementation Specification Freeze

**Date:** December 23, 2026
**Stage:** `11.7` — Spatial/Patch-Level Contrastive Distillation Loss (Thermal Teacher → AOS Student)
**Scope Guard:** Strictly compares contrastive distillation (**Arm 2**, **Arm 2b**) against reused Stage 11.6 controls (**Arm 0**, **Arm 1**, **Arm 1b**). **Boundary silhouette ground truth (Stage 11.8), protected `TEST` evaluation, and manuscript writing are strictly excluded.**

---

## 1. Research Question & Continuity from Stage 11.6

Stage 11.6 demonstrated that non-contrastive pyramid feature KD (`Arm 1`) strongly improves cross-representation transfer over a matched non-distilled control (`Arm 0`: `OOF MR-25 R25 0.8750 → 0.9635`, `p=0.030` scene-clustered; `Arm 1b`: `0.9740`, `p=0.002`), while leaving two open limitations:
1. **AOS `LOSO FP25` budget overshoot:** `0.5333` (`Arm 1`) and `0.5667` (`Arm 1b`), both above the `0.425` target (whereas preserved `16C.7` achieved `0.3333`).
2. **In-domain IR `val600` recall trade-off:** `R50` dipped `0.9467 → 0.9233` (`Arm 1`) / `0.9267` (`Arm 1b`) under matched `area=64, p90, thr=0.99`.

Stage 11.7 tests whether **collision-guarded spatial/patch-level InfoNCE distillation** sharpens person-vs.-background discriminability across sharp LWIR (`R0_single_view`) and pixel-aligned AOS integral reconstructions (`0.0 px` error) without modifying the `DinoUNetInspired` inference architecture (`2,924,281` trainable parameters).

---

## 2. Reused Controls & Zero-Leakage 6-Fold LOSO Protocol

- **Reused unchanged from Stage 11.6 (not retrained, SHA-256 verified):**
  - `arm0_nodistill` (`all`, `1` model): `L_seg` only.
  - `arm1_feat_kd` (`O1..O6`, `6` folds): `L_seg + 0.5 * L_feat` (cosine + std-L2).
  - `arm1b_feat_prob_kd` (`O1..O6`, `6` folds): `L_seg + 0.5 * L_feat + 0.25 * L_prob` (soft-prob BCE).
- **Exact same splits, backbone, and budget:**
  - Frozen backbone: `facebook/dinov3-vits16-pretrain-lvd1689m` (`4610ad75...`), `16C.7` teacher (`2fede9b9...`).
  - `ForestPersonsIR train400` Otsu pseudo-masks, `256×320` FP32, `10` epochs, `batch_size=4`, `distill_batch_size=4`, `AdamW(lr=3e-4, wd=1e-4)`, `grad_clip=5.0`, `seed=20261210`.
  - Unlabeled distillation pool for fold $s \in \{\text{O1..O6}\}$: **only** $\text{O}\setminus\{s\}$ (`25` viewpoints × `10` MR-18C modes = `250` pairs). Held-out scene $s$, empty forests `F8, F10`, and all protected `TEST` splits (`IR test1376`, `AOS F0–F7, F9, F11`) are strictly excluded (`verify_fold_disjointness`). Zero AOS ground-truth labels enter training.

---

## 3. Contrastive Loss Formulation & Frozen Hyperparameters

For each FAPM scale $k \in \{F_4, F_8, F_{16}, F_{32}\}$ with spatial grid $H_k \times W_k$:

1. **Salience-balanced CPU anchor sampling (zero GT labels):**
   - Draw $M_k = \min(A_k, H_k W_k)$ spatial anchors per image with $A = (128, 128, 128, 80)$ (total $N_k = 4 \cdot M_k$ pairs per step).
   - Up to `50%` of anchors are drawn from teacher-salient pixels (`p_T >= 0.15`, downsampled via area pooling to $H_k \times W_k$), and the remaining anchors are sampled uniformly from background pixels (`p_T < 0.15`).
2. **Positive pairs:** Pixel-aligned student/teacher vectors $(s_i, \text{sg}[t_i])$ at identical `(batch, y, x)` coordinates after L2 normalization along the channel dimension.
3. **Collision-guarded negative mask (`valid_neg[i, j]`):** Exclude:
   - Self ($j = i$, placed in numerator).
   - Same-image spatial neighbors within Chebyshev radius $r = 1$ (prevents pushing adjacent pixels of the same person apart).
   - Teacher-space false-negative collisions where $\cos(t_i, t_j) > 0.85$ (prevents pushing same-person across views or semantically identical background patches apart).
   - **Numerical safety fallback:** If a row has zero valid negatives, unmask all cross-image keys ($b_j \neq b_i$).
4. **Stabilized FP32 InfoNCE:**
   $$\mathcal{L}_{\text{ctr}}^{(k)} = \frac{1}{N_k} \sum_{i=1}^{N_k} \left[ \operatorname{logsumexp}_{j \in \{i\} \cup \mathcal{N}(i)} \left(\frac{s_i^\top \text{sg}[t_j]}{\tau}\right) - \frac{s_i^\top \text{sg}[t_i]}{\tau} \right], \quad \tau = 0.10$$
   $$\mathcal{L}_{\text{ctr}} = \frac{1}{4}\sum_{k} \mathcal{L}_{\text{ctr}}^{(k)}$$

### Frozen Arm Definitions

| Arm | `λ_feat` | `λ_ctr` | `τ` | `fn_cos_thr` | `neighbor_r` | Folds | Purpose |
|---|---:|---:|---:|---:|---:|---|---|
| `arm2_contrastive_kd` | `0.00` | `0.10` | `0.10` | `0.85` | `1` | `O1..O6` (6) | Pure contrastive KD pilot |
| `arm2b_feat_contrastive_kd` | `0.50` | `0.10` | `0.10` | `0.85` | `1` | `O1..O6` (6) | Combined feature + contrastive KD |
| `diag_tau007` | `0.00` | `0.10` | `0.07` | `0.85` | `1` | `O6` (1) | Post-hoc temperature sensitivity |
| `diag_tau020` | `0.00` | `0.10` | `0.20` | `0.85` | `1` | `O6` (1) | Post-hoc temperature sensitivity |
| `diag_noguard` | `0.00` | `0.10` | `0.10` | `1.01` | `0` | `O6` (1) | Post-hoc FN-guard ablation |

Diagnostic `O6` ablations are strictly exploratory and are **never** used to retune primary arms `Arm 2` / `Arm 2b` after inspecting validation outcomes.
