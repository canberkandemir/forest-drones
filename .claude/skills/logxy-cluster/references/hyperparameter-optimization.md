# Hyperparameter Optimization & MALA Technical Assessment

Full technical audit: [`docs/reports/mala_hyperopt_feasibility_audit_2026-12-10.md`](../../../../docs/reports/mala_hyperopt_feasibility_audit_2026-12-10.md).

## 1. MALA (Materials Learning Algorithms) Compatibility Verdict

- **Do NOT install or wire MALA directly into the LogXY CV detection pipeline.**
  MALA's `HyperOptOptuna`, `HyperOptOAT`, `HyperOptNASWOT`, and `ObjectiveBase`
  are tightly coupled to `mala.Parameters`, `mala.DataHandler` (atomic/LDOS
  snapshots), `mala.Network` (feed-forward MLPs), and `mala.Trainer`.
- **Use native Optuna + Deterministic Grid Search directly:** MALA's own
  distributed HPO backend is Optuna. Running **native Optuna** (`optuna` with
  seeded TPE + SQLite/PostgreSQL storage) or **deterministic grid search**
  provides identical parallel HPC capabilities with zero ML-DFT/ASE/OAPackage
  dependency conflicts.
- **Conditional MALA track:** Keep MALA isolated in a separate virtual
  environment only if the supervisor supplies explicit materials-science or
  DFT-adjacent cases.

## 2. Inference Hyperparameter Optimization Rules

- **Prefer cached predictions / cached mask probabilities** (zero repeated GPU
  inference whenever only post-processing parameters vary).
- **Eligible search parameters (architecture-dependent):**
  - `DinoUNetInspired` (immediate priority — Phase 16C.7): `mask_threshold`,
    `min_area`, connected-component score aggregator (`mean`/`p90`/`max`).
  - High-altitude thermal SAHI (`POP`, `AIResQ`, `WiSARD`): `sahi_tiles`
    (`none`/`2x2`/`full+2x2`), `sahi_overlap`, `nms_threshold`.
  - Alignment-verified multimodal fusion (`WiSARD`, `AOS`): fusion weight
    `alpha`, score temperature.
- **Excluded / retired:** Generic RGB FCOS NMS/confidence/box-scaling/TTA sweeps
  already closed by Phases 8, 16A.1, and 16A.2.
- **Protocol guardrails:**
  - Select strictly on a **disjoint calibration partition** (never `val` or
    protected `test`).
  - Enforce the `0.425` FP/image reference budget (with optional conservative
    margin `<=0.30` when calibrating on a single sequence).
  - Never claim full ranked `COCO AP` improves from merely shifting an operating
    confidence threshold.

## 3. AOS Optical/Geometric Image-Formation HPO (`MR-18`)

Distinct from detector post-processing (`MR-02`) and fine-tuning (`MR-11`),
AOS multi-view pipelines expose upstream optical/geometric parameters
(*focal-plane height, X/Y tilt, aperture size, view count `N`, pose focus,
AHE normalization*; see `docs/planning/AOS_RESEARCH_EXTENSION_2026-12-10.md`).
Use deterministic Grid Search or native Optuna strictly on TRAIN/VALID scenes
(zero-download focal sweep on `Zenodo 6382373` filenames or Flight `F0` DEM
via `LFR_SIMPLE`); never tune on protected `TEST` scenes.

## 4. Fine-Tuning Hyperparameter Optimization (HPC Cluster)

- Bound search spaces tightly (2–5 high-leverage parameters such as `lr_head`,
  `lr_lora`, `lora_rank ∈ {4, 8}`, `replay_ratio`, `image_size`, `epochs`).
- Launch parallel independent trials via `configs/hpc/slurm_array_independent.sh`
  (Sobol/grid queue file indexed by `$SLURM_ARRAY_TASK_ID`, or Optuna workers
  sharing a PostgreSQL/SQLite study).
- Log every trial configuration, calibration objective, constraint status, final
  selected config, and independent evaluation metrics to mandatory online W&B.
