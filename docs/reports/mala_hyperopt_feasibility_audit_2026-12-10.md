# MALA Hyperparameter Optimization Technical Feasibility Audit & LogXY Optimization Framework

**Date:** 2026-12-10  
**Trigger:** Supervisor Dr. Davide Baroli asked on 2026-12-10: *"Can u use mala /"* → *"Materials Learning Algorithms (MALA)"* → *"Inference hyper parmameter"* / *"Finevtuning"* and offered to send *"some hige case"* during the weekend (exact scope unconfirmed).  
**Status:** Read-only technical feasibility audit. MALA is **not** installed in any canonical LogXY environment, and no unverified MALA integration was written.

---

## 1. Executive Verdict

- **Direct MALA reuse for DINOv3 / YOLO / Dino U-Net computer vision workloads is NOT recommended.** MALA (`https://github.com/mala-project/mala`, `https://mala-project.github.io/mala/`) is a specialized PyTorch framework for machine-learning Density Functional Theory (ML-DFT) surrogates developed by Sandia National Laboratories and CASUS. Its hyperparameter optimization layer (`HyperOpt`, `HyperOptOptuna`, `HyperOptOAT`, `HyperOptNASWOT`, `ObjectiveBase`) is architected around `mala.Parameters`, `mala.DataHandler` (atomic descriptors / local density of states snapshots), `mala.Network` (feed-forward MLPs), and `mala.Trainer`.
- **What IS reusable conceptually:** MALA itself delegates distributed hyperparameter optimization to **Optuna** (`HyperOptOptuna`), complements it with **Orthogonal Array Tuning (OAT)** for structured low-budget sweeps, and uses **NASWOT** (ReLU linear-region scoring) as a training-free proxy for MLPs.
- **Recommended solution for LogXY computer vision:** Use **native Optuna** (`optuna` with SQLite/PostgreSQL storage + TPE/CmaEs/Grid samplers + explicit seeding + W&B trial logging) directly against LogXY's own objective functions, rather than wrapping DINOv3/FCOS/DinoUNetInspired inside MALA's DFT `DataHandler`/`Parameters`/`ObjectiveBase` stack.
- **Conditional track for Davide's weekend cases:** If Davide sends materials-science or DFT-adjacent cases (*"hige case"* — meaning unconfirmed; may refer to large-scale HPC or materials test cases), isolate MALA in a dedicated virtual environment (`requirements-mala.txt`, separate from `.venv-dinov3` and `.venv-yolo`) under a separate experimental track without contaminating the CV detection pipeline.

---

## 2. Detailed MALA Component Audit

Audited against official repository (`https://github.com/mala-project/mala`) and API documentation (`https://mala-project.github.io/mala/`):

| MALA Component | Purpose in MALA | Coupling to ML-DFT / Materials Science | Reusable Directly for LogXY CV? | Technical Assessment |
|---|---|---|---|---|
| `mala.Parameters` / `ParametersHyperOptimizer` | Centralized JSON-serializable global config for data, descriptors, network, runner, hyperopt | **High** — encodes DFT grid, bispectrum/SNAP descriptors, LDOS targets, MLP layer lists | **No** | Does not model vision backbones, LoRA configs, COCO/YOLO datasets, NMS/SAHI/mask post-processing, or FROC constraints |
| `mala.datahub.DataHandler` / `DataHandlerBase` | Loads, scales, and mixes atomic descriptor snapshots and target LDOS arrays | **Very high** — assumes NumPy/OpenPMD/ASE atomic snapshots | **No** | Cannot load COCO image/box tensors, thermal pseudo-masks, or saved detection predictions without writing a synthetic shim |
| `mala.network.objective_base.ObjectiveBase` | Parses Optuna/OAT trials and executes `mala.Network` + `mala.Trainer` training loop | **High** — hardcoded around MALA's `Parameters` + `DataHandler` + `Trainer` | **No** | Passing a custom DINOv3/FCOS/DinoUNetInspired objective requires subclassing/bypassing `ObjectiveBase` entirely — at which point native Optuna is strictly simpler |
| `mala.network.hyper_opt_optuna.HyperOptOptuna` | Wraps `optuna.Study` (`perform_study`, `resume_checkpoint`, `set_optimal_parameters`, RDB distributed storage) | **Medium-High** — wrapper calls `ObjectiveBase` + `mala.Parameters` | **No (use native Optuna directly)** | All underlying search/pruning/persistence/parallel-worker capabilities come from `optuna` itself |
| `mala.network.hyper_opt_oat.HyperOptOAT` | Orthogonal Array Tuning (structured fractional-factorial design via `OAPackage`) | **Medium** — coupled to MALA's hyperparameter list abstraction | **Conceptually only** | Useful for small discrete grids, but for 2–4 inference parameters exact grid search or Sobol/Optuna is cleaner with zero `OAPackage` C++ build risk |
| `mala.network.hyper_opt_naswot.HyperOptNASWOT` | Training-free NAS using ReLU Jacobian / linear-region score (MPI-parallelizable) | **High + architecture mismatch** — targets feed-forward ReLU MLPs | **No** | Invalid for frozen ViT-S/16 (`GELU`), LoRA adapters, and post-processing inference hyperparameters |
| Heavy / specialized dependencies | ASE, LAMMPS/OpenPMD/MPI/Horovod/OAPackage (optional or core depending on build) | **High** | **Risk** | Importing MALA into `.venv-dinov3` risks dependency conflicts with `transformers 5.x`, `torch`, and macOS MPS / Linux CUDA stacks |

### Answers to the 7 Audit Questions

1. **Tightly coupled to ML-DFT:** `Descriptor`, `Target` (LDOS/DOS/density), `DataHandler`, `ASE` calculator, `Parameters` descriptor/physics sections, `Network` (MLP), `Trainer`, and `ObjectiveBase`.
2. **General-purpose optimization methods inside MALA:** Optuna TPE/distributed studies, Orthogonal Array Tuning (experimental design), and checkpointed trial persistence.
3. **Can a custom DINOv3 objective be passed directly?** Not cleanly via MALA's documented `HyperOptOptuna(params, data_handler)` workflow; `ObjectiveBase` expects MALA's own `Parameters`, `DataHandler`, and `Trainer`.
4. **Can MALA operate on detection/segmentation models without DFT descriptors/targets?** No, not without stubbing out `DataHandler` and replacing `ObjectiveBase`.
5. **Is a small adapter technically reasonable?** **No.** A shim wrapping LogXY inside `mala.Parameters`/`ObjectiveBase` would add fragile glue code and materials-science dependencies merely to reach `optuna.create_study(...)`, which is already a standalone lightweight Python package.
6. **Does native Optuna provide the same capabilities more cleanly?** **Yes — strictly cleaner, faster, better maintained, and zero physics-stack bloat**, with identical SQLite/PostgreSQL multi-node parallel worker support across Davide's 20-node cluster.
7. **Does MALA add unnecessary dependencies?** **Yes** (atomic simulation / physics / optional MPI & OAPackage ecosystem). Keep MALA completely isolated unless Davide supplies an explicit materials-science use case.

---

## 3. Method Comparison & Recommendations

| Method | Best Use in LogXY | Strengths | Limitations | Verdict |
|---|---|---|---|---|
| **Exact Deterministic Grid Search** | Low-dimensional (2–4 params) **cached-prediction / cached-mask inference calibration** (e.g., `DinoUNetInspired` `mask_threshold × min_area × score_agg`) | 100% deterministic, exhaustive, zero extra dependencies, seconds on CPU | Scales exponentially beyond ~4 parameters | **Primary for Phase 16C.7 (`DinoUNetInspired` calibration) & small inference sweeps** |
| **Native Optuna (`TPE` + SQLite/PostgreSQL)** | Medium-dimensional (4–10 params) **inference HPO** (SAHI/fusion/post-proc) & **cluster fine-tuning HPO** (LR, LoRA rank/alpha, replay ratio, epochs) | Exact same engine behind MALA `HyperOptOptuna`; supports constrained objectives, multi-objective Pareto (AP75 vs latency/FP), pruning, and parallel independent GPU workers via shared RDB on cluster | Requires `optuna` (~lightweight pure Python) | **Primary general-purpose HPO engine (replaces direct MALA reuse)** |
| **Random / Sobol Quasi-Random Search** | Initial bounded sanity baseline for fine-tuning HPO (10–20 trials) | Embarrassingly parallel across SLURM job arrays (`configs/hpc/slurm_array_independent.sh`) with zero database coordination | Less sample-efficient than Bayesian TPE beyond ~15 trials | **Primary for initial parallel cluster job arrays** |
| **W&B Sweeps** | Optional tracking/visualization overlay on top of Optuna or SLURM arrays | Native W&B parallel-coordinates charts and run grouping | Tighter cloud controller coupling; less deterministic offline resume than local Optuna RDB | **Use W&B for mandatory logging/dashboards; keep search control local in Grid/Optuna** |
| **Direct MALA Integration** | Only if Davide provides explicit ML-DFT / materials-science workloads | Native ML-DFT pipeline | Tightly coupled to atomic descriptors/MLPs; redundant wrapper over Optuna for CV | **Do NOT use for CV pipeline; keep as separate conditional track** |

### Concrete Recommendations by Task

- **A. Inference Hyperparameter Optimization:**
  1. For 2–4 post-processing parameters over **cached probability maps or saved raw detections** (zero repeated GPU inference): **Deterministic Grid Search** strictly on the disjoint calibration split under the `FP/image <= 0.425` constraint.
  2. For 5+ inference parameters (e.g., WiSARD/AOS fusion weights + SAHI tile size/overlap + mask/NMS thresholds): **Native Optuna (seeded TPE)** with constraint penalty on `FP/image > 0.425` and multi-objective tracking of `AP75`, `Recall`, and `latency`.
- **B. Model Fine-Tuning Hyperparameter Optimization:**
  - Bounded **Native Optuna (seeded TPE + Median/Hyperband pruning only on calibration split)** over architecture-specific minimal search spaces (e.g., `lr_head`, `lr_lora`, `lora_rank ∈ {4, 8}`, `replay_ratio`, `image_size`, `epochs`). Never tune all 15+ parameters simultaneously.
- **C. Parallel GPU Trial Execution on 20-Node Cluster:**
  - Launch independent single-GPU worker jobs via `configs/hpc/slurm_array_independent.sh` (or PBS/LSF + `run_portable_job.sh`), each connecting to a shared Optuna storage URL on shared storage (PostgreSQL preferred for >4 concurrent writers; or pre-generated Sobol/grid parameter table indexed by `$SLURM_ARRAY_TASK_ID` requiring zero DB locks!).

---

## 4. Bounded Inference Optimization Framework (Protocol Specification)

Before any inference HPO study starts, its protocol JSON must prespecify:

1. **Eligible search space (excluding retired dead ends):**
   - **Allowed only where scientifically justified by architecture/dataset:**
     - `DinoUNetInspired` thermal/RGB: `mask_threshold`, `min_area`, connected-component confidence aggregator (`mean`, `max`, `p90`, `area_weighted`), optional morphological opening/closing.
     - High-altitude thermal SAHI (`POP`, `AIResQ`, `WiSARD`): `tile_grid` (`1x1`, `2x2`, `full+2x2`), `overlap`, `merge_iou`.
     - Multimodal fusion (`WiSARD`, `AOS` after registration gate): modality fusion weight `alpha`, score calibration temperature.
   - **Retired / excluded on canonical ForestPersons RGB FCOS:** generic NMS IoU sweeps, generic score scaling, global box scaling, and TTA/WBF sweeps already shown negative in Phases 8/16A.1/16A.2.
2. **Partitioning & leakage guard:**
   - **Calibration partition ONLY** for trial selection; **never** select hyperparameters on protected validation (`val600`, `holdout1200`) or locked test (`test1376`, `POP test900`, `AIResQ 1988`, `WiSARD test`).
   - Where historical `calibration100` (`seq 056`) is single-sequence or historically exposed, record that limitation explicitly and prefer multi-sequence / nested group-disjoint calibration splits on full-dataset runs.
3. **Constrained objective & tie-breaking:**
   - **Hard constraint:** Calibration `FP/image <= 0.425` (with optional conservative margin `<= 0.35` when single-sequence transfer variance is known, e.g., `IR seq 056` → `val600`).
   - **Primary objective:** Maximize calibration `Recall@IoU50` (or `F1` / `IoU75 recall` when localization is primary) subject to `FP/image <= budget`.
   - **Tie-breaker:** Lower `FP/image` → higher `IoU75 recall` → lower `ms/image` latency → deterministic parameter order.
   - **Important integrity rule:** Changing an operating confidence threshold does **not** improve full ranked `COCO AP`; only changes that alter box geometry, candidate generation, or ranking (`mask_threshold`, `min_area`, component scoring, SAHI, fusion) can affect `AP`/`AP75`.
4. **Mandatory online W&B logging:** Log trial config, calibration objective, constraint satisfaction, selected locked config, independent evaluation metrics, latency, and memory to online W&B (aggregate tables/charts only; zero images/predictions/weights).
