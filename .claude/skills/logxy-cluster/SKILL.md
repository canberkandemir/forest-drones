---
name: logxy-cluster
description: Autonomous execution and research continuation skill for the LogXY aerial person-detection repository on CPU, single-GPU CUDA, Apple MPS, and multi-node HPC clusters. Covers Stage 9 selected pipelines (30 profiles across RGB, thermal, real AOS geometric consensus, multimodal rescue/WBF, SAHI, and synthetic synchronized swarms), historical subset and full-dataset preparation, Frozen/LoRA DINOv3 Full-MVR FCOS, YOLO11s, DinoUNetInspired, locked-threshold evaluation, checkpoint SHA-256 verification, known operational limits, and mandatory online Weights & Biases tracking.
compatibility: Requires Python 3.11-3.13, PyTorch (CPU, CUDA, or MPS), and external datasets/checkpoints configured via LOGXY_* environment variables. Works on Linux HPC clusters (SLURM, PBS, LSF, bare-metal) and local workstations.
metadata:
  repository: https://github.com/canberkandemir/forest-drones
  primary_rules: AGENTS.md
  precision_default: fp32
  fp_reference_budget: "0.425"
---

# LogXY Cluster Research Execution Skill

Use this skill to execute, reproduce, and scale LogXY computer vision research
on external workstations and HPC clusters without relying on any personal
developer machine.

Always read and respect [`AGENTS.md`](../../../AGENTS.md) before modifying code
or running experiments.

## Core Principles

1. **Discover before executing:** Never assume GPU count, VRAM, CUDA version,
   job scheduler (SLURM vs. PBS/LSF/none), shared storage, or network access.
   Always run an environment and cluster audit first.
2. **Portable paths only:** Use `LOGXY_DATA_ROOT`, `LOGXY_OUTPUT_ROOT`,
   `LOGXY_CHECKPOINT_ROOT`, `LOGXY_FEATURE_CACHE_ROOT`, and
   `LOGXY_EXPERIMENT_TRACKING_ROOT`. Set `PYTHONPATH="$PWD/src:$PWD"`.
3. **Two explicit execution modes:**
   - **Historical subset reproduction mode:** Reproduces exact published subset
     budgets, seeds, epochs, image sizes, and locked calibration thresholds.
   - **Full-dataset cluster mode:** Trains and evaluates on full official
     partitions (`ForestPersons`, `ForestPersonsIR`, `POP`) with configurable
     batch sizes, workers, and GPU budgets while strictly preserving official
     `train` / `calibration` / `val` / `test` separation.
4. **Protocol integrity:**
   - Never combine `train`, `calibration`, `val`, and `test` partitions into one
     training set.
   - Never tune confidence or mask thresholds on validation or test sets.
   - Never treat `ForestBelongings` as verified person-free negative training
     data; use it strictly for conservative false-positive attribution.
   - Never train on `AIResQ`; use it strictly as an independent zero-shot
     thermal benchmark.
   - Keep `Full-MVR` terminology accurate: it aggregates intermediate DINOv3
     transformer blocks `(3, 6, 9, 12)` from a single image, **not** multi-view
     image fusion.
   - Do not repeat retired localization dead ends (generic FCOS GIoU/CIoU/DFL,
     generic NMS/FPN/box-refinement/TOOD/legacy stride-8 U-Net FCOS, or
     confidence re-ranking).
5. **Mandatory online Weights & Biases tracking:** Initialize online W&B before
   every actual training, evaluation, or tracked research inference run. Abort
   on initialization failure; never silently downgrade to offline mode. Never
   upload datasets, images, annotations, raw predictions, checkpoints, feature
   caches, or credentials.
6. **FP32 reference precision:** Keep `--precision fp32` as the default. Reduced
   precision (`fp16` / `bf16`) is CUDA-only and opt-in.
7. **Honest hardware claims:** Never claim NVIDIA CUDA execution is verified
   until run on real NVIDIA hardware. Do not claim PyTorch DDP or multi-node
   distributed training is supported — prioritize independent parallel jobs and
   job arrays across nodes/GPUs.
8. **Do not repeat retired or rejected approaches:** Keep closed MR-23
   single-stage joint FCOS+seg replacement of standalone Dino U-Net, MR-21 SAAI
   reranking/gating on MR-25 or RGB, sequential full-aperture multi-view fusion
   on moving targets (`1.2 m/s`), passive image-based blind-spot AUROC
   certification (`0.0915–0.1360`), automated RGB-only AOS, action-free
   DINO-WM, and retired FCOS localization losses/heads.

## Final Selected Reference Pipelines (Stage 9)

All 30 archived configurations (`configs/final_selection/*.json`), 20 routing rules, and 11 checkpoint mappings are summarized in [`docs/showcase/model_zoo.md`](../../../docs/showcase/model_zoo.md) and [`docs/showcase/architecture.md`](../../../docs/showcase/architecture.md):

| Regime / Priority | Selected Profile | Architecture / Combination | Verified Headline Metrics & Boundary |
|---|---|---|---|
| **RGB Single-Frame** | `rgb` | `YOLO11s` (`train5000`, thr `0.04`) | `ForestPersons holdout1200`: `AP50 0.9027`, `AP75 0.6247`, `R50 90.62%`, `FP 0.337` (exposed folders) |
| **Thermal Single-Frame** | `thermal` | `DINOv3 LoRA Full-MVR FCOS` (`train3000`, thr `0.58`) | `ForestPersonsIR val600`: `R50 99.83%`, `AP75 0.6095`, `FP 0.365`; `thermal_quiet` (`Frozen 3000`) cuts FP to `0.232` |
| **Static Multi-View Thermal (Reference)** | `geometry` | `Dino U-Net Pseudo 16C.7` (`MR-25` 16-view consensus) | Real `AOS 4024677`: `FROC25 99.48%`, `LOSO R25 97.50%`, `FP25 0.333`, empty `0.000` |
| **Static MV + MM Recall Reference** | `rescue` | `Thermal consensus` + matched `RGB LoRA Full-MVR` rescue | Real `AOS`: `LOSO R25 98.83%`, `FROC25 99.48%`, `AP50 0.5558`, `FP25 0.333`, empty `0.000` (fold cutoffs unexported) |
| **Static MV + MM Weighted Boxes** | `weighted` | Alignment-tolerant WBF (`18 px` center tol, `weight_th=0.80`) | Real `AOS`: `LOSO R25 98.83%`, `AP50 0.5847`, `FROC25 99.48%`, `FP25 0.400` (`0.025` margin) |
| **Static Localization (Conditional / Over Budget)** | `localize` | Per-view RGB refinement (`floor 0.15`) → consensus | Real `AOS`: `AP50 0.9080`, `R50 92.88%`, **`FP25 0.467 > 0.425` (over budget; research only)** |
| **Moving Targets (Synthetic Only)** | `sync` / `sync_weighted` | Synchronized 16-view swarm observations (`1.2 m/s`) | Paired simulation: `FROC25 77.78%`, `FP 0.000` (`sequential` failed at `21` ghost FPs; no physical validation) |

## Reference Guides (Load On Demand)

Read only the supporting guide(s) needed for the active request:

- **Architecture & model selection:** [`references/architecture-selection.md`](references/architecture-selection.md)
- **Research history, limitations & continuation:** [`references/research-continuation.md`](references/research-continuation.md)
- **Datasets & pseudo-masks (subset + full + WiSARD/AOS):** [`references/dataset-preparation.md`](references/dataset-preparation.md)
- **Training workflows (subset + full + resume):** [`references/training.md`](references/training.md)
- **Inference workflows (MVR, YOLO, Dino U-Net, SAHI):** [`references/inference.md`](references/inference.md)
- **Hyperparameter optimization & MALA assessment:** [`references/hyperparameter-optimization.md`](references/hyperparameter-optimization.md)
- **Evaluation, FROC & statistical protocols:** [`references/evaluation.md`](references/evaluation.md)
- **CPU, CUDA GPU & HPC cluster execution:** [`references/hpc-execution.md`](references/hpc-execution.md)
- **Mandatory W&B tracking & dashboards:** [`references/experiment-tracking.md`](references/experiment-tracking.md)
- **Troubleshooting & failure gates:** [`references/troubleshooting.md`](references/troubleshooting.md)

Existing repository documentation reused by this skill:
[`docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md`](../../../docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md),
[`docs/planning/AOS_RESEARCH_EXTENSION_2026-12-10.md`](../../../docs/planning/AOS_RESEARCH_EXTENSION_2026-12-10.md),
[`docs/research/bimber_relevant_publications.md`](../../../docs/research/bimber_relevant_publications.md),
[`docs/CHECKPOINT_TRANSFER_INVENTORY.md`](../../../docs/CHECKPOINT_TRANSFER_INVENTORY.md),
[`docs/reports/mala_hyperopt_feasibility_audit_2026-12-10.md`](../../../docs/reports/mala_hyperopt_feasibility_audit_2026-12-10.md),
[`docs/reports/wisard_and_aos_literature_audit_2026-12-10.md`](../../../docs/reports/wisard_and_aos_literature_audit_2026-12-10.md),
[`docs/INSTALLATION.md`](../../../docs/INSTALLATION.md),
[`docs/DATASETS.md`](../../../docs/DATASETS.md),
[`docs/CHECKPOINTS.md`](../../../docs/CHECKPOINTS.md),
[`docs/REPOSITORY_MAP.md`](../../../docs/REPOSITORY_MAP.md),
[`docs/TRAINING.md`](../../../docs/TRAINING.md),
[`docs/EVALUATION.md`](../../../docs/EVALUATION.md),
[`docs/GPU_REPRODUCTION.md`](../../../docs/GPU_REPRODUCTION.md),
[`docs/ARCHITECTURE.md`](../../../docs/ARCHITECTURE.md),
[`docs/showcase/model_zoo.md`](../../../docs/showcase/model_zoo.md),
[`docs/showcase/architecture.md`](../../../docs/showcase/architecture.md),
[`docs/showcase/reproducibility.md`](../../../docs/showcase/reproducibility.md),
[`docs/reports/mr13_final_benchmark_consolidation_2026-12-13.md`](../../../docs/reports/mr13_final_benchmark_consolidation_2026-12-13.md),
[`docs/reports/final_model_pipeline_selection_2026-12-13.md`](../../../docs/reports/final_model_pipeline_selection_2026-12-13.md),
[`reports/wandb_delivery/README.md`](../../../reports/wandb_delivery/README.md),
[`reports/delivery/README.md`](../../../reports/delivery/README.md),
[`configs/checkpoints.json`](../../../configs/checkpoints.json), and
[`configs/hpc/README.md`](../../../configs/hpc/README.md).

## Standard Invocation Patterns

Users invoke this skill using natural-language subcommands such as the examples
below. Resolve every invocation into verified repository commands — never invent
CLI flags or URLs.

### 1. `/logxy-cluster audit`
- **Prerequisites:** Cloned repository, activated Python environment, `PYTHONPATH="$PWD/src:$PWD"`.
- **Steps:**
  1. Run hardware, OS, GPU, scheduler, and storage discovery from `references/hpc-execution.md`.
  2. Run `python scripts/logxy_validate.py environment --device auto`.
  3. If `LOGXY_*` vars are configured, run `python scripts/logxy_validate.py config --config configs/portable.example.json` and check checkpoint hashes with `python scripts/logxy_validate.py checkpoints --manifest configs/checkpoints.json --checkpoint-root "$LOGXY_CHECKPOINT_ROOT" --tier core` (or `--tier all`).
  4. Verify W&B online auth status (`WANDB_API_KEY` or `~/.netrc`) and Hugging Face DINOv3 cache/access without printing secrets.
- **Expected outputs:** Structured JSON environment/path report + cluster capability summary (CPU/RAM/GPU/VRAM/CUDA/scheduler/wall-time/storage).
- **Validation & stop conditions:** Stop and report plainly if PyTorch CUDA driver mismatch, missing `LOGXY_*` roots, failed checkpoint SHA-256, or missing W&B/HF auth blocks execution.

### 2. `/logxy-cluster prepare-data ForestPersonsIR` (or `ForestPersons`, `ForestBelongings`, `POP`, `AIResQ`, `--full`)
- **Prerequisites:** Confirmed upstream dataset authorization/license (Hugging Face gated access for ETRI datasets; official Zenodo archive for AIResQ; verified POP archive) and sufficient disk space under `$LOGXY_DATA_ROOT`.
- **Steps:** Follow `references/dataset-preparation.md`:
  - **Subset reproduction:** Use `scripts/prepare_forestpersons_ir_pilot.py`, `scripts/prepare_forestpersons_ir_scaling.py`, `scripts/prepare_forestpersons_ir_test.py`, `scripts/download_forestpersons_subset_verified.py`, `scripts/prepare_phase16a5_pop.py`, or `scripts/verify_phase16c2_archive.py` + `scripts/audit_phase16c2_airesq.py`.
  - **Full-dataset mode:** Generate split-preserving non-overlapping manifests via `scripts/prepare_full_dataset_manifests.py --dataset <forestpersons|forestpersons_ir|pop> ...` and convert YOLO splits with `scripts/prepare_yolo_forestpersons.py` or `scripts/prepare_phase16a6_thermal_yolo.py`.
- **Expected outputs:** Verified image trees, COCO annotations, split manifests, and `audit.json` / `manifest_audit.json`.
- **Validation & stop conditions:** Run `python scripts/logxy_validate.py dataset --dataset-root ... --manifest ... --disjoint-from ... --open-images`. Abort immediately on any checksum mismatch, missing file, unreadable image, or cross-split overlap.

### 3. `/logxy-cluster train thermal-frozen` (supports subset or full-dataset mode)
- **Prerequisites:** Verified `ForestPersonsIR` train + calibration splits, online W&B credentials, cached or accessible `facebook/dinov3-vits16-pretrain-lvd1689m`.
- **Steps:** Follow `references/training.md`:
  - Run `scripts/train_dinov3_lora_mvr_fcos.py --arm frozen --fresh-mvr-head --canonical-final-layer --root ... --manifest ... --expected-samples <N> --output-dir ... --device auto --wandb-mode online` (or cached-feature training via `scripts/cache_dinov3_features.py` → `scripts/cache_dinov3_mvr_features.py` → `scripts/train_dinov3_mvr_fcos.py --arm mvr`).
- **Expected outputs:** Non-overlapping output directory with `run_config.json`, `latest.pt`/`final.pt`, W&B online run URL, and local tracking JSON/CSV.
- **Validation & stop conditions:** Confirm non-zero finite losses, exact expected sample count, and online W&B run creation. Abort if W&B fails or output directory already exists without `--resume`.

### 4. `/logxy-cluster train thermal-lora` (or `rgb-lora` / resume clean-B400 LoRA)
- **Prerequisites:** CUDA GPU (≥16 GB VRAM recommended; ≥24 GB preferred for long RGB/full-dataset LoRA), verified train manifest, online W&B credentials.
- **Steps:** Follow `references/training.md` using `scripts/train_dinov3_lora_mvr_fcos.py --arm lora` (online image-based training only; never feature caches). For resuming an interrupted run, verify optimizer/manifest/config digests before passing `--resume`.
- **Expected outputs:** `latest.pt`, `final.pt`, `run_config.json`, finite `lora` and `mvr_fcos` gradient snapshots, W&B online run.
- **Validation & stop conditions:** Stop on non-finite loss/gradients, CUDA OOM (adjust `--gradient-accumulation` only if starting a new non-historical run), or resume digest mismatch.

### 5. `/logxy-cluster train dino-unet-thermal` (or `dino-unet-rgb`)
- **Prerequisites:** Verified COCO `train`, `calibration`, and `val` splits (disjoint sequences/scenes), online W&B credentials, pretrained DINOv3 ViT-S/16 backbone.
- **Steps:** Follow `references/training.md`:
  - **Historical 2-arm thermal pilot reproduction:** `scripts/run_phase16c6_dino_unet_thermal.py --dataset-root ... --output-dir ... --device auto --wandb-mode online`.
  - **Configurable / full-dataset RGB or Thermal training:** `scripts/train_dino_unet.py --modality <thermal|rgb> --mask-mode <thermal_pseudo_mask|box_mask> --image-root ... --train-annotations ... --calibration-annotations ... --val-annotations ... --epochs ... --batch-size ... --num-workers ... --device auto --wandb-mode online`.
- **Expected outputs:** `latest.pt`, `dino_unet_trainable.pt`, `summary.json`, calibration-locked `val_predictions_coco.json` (and optional `test_predictions_coco.json`), online W&B run.
- **Validation & stop conditions:** Confirm zero split overlap, finite BCE+Dice loss, and inspect transferred `fp_per_image` against the `0.425` budget (remembering Phase 16C.7 calibration reduced `val600` FP50 to `0.3067`, while `test1376` remains untouched).

### 6. `/logxy-cluster infer thermal-frozen` (or `rgb-frozen`, `thermal-lora`, `yolo11s`, `+sahi`)
- **Prerequisites:** SHA-256 verified checkpoint under `$LOGXY_CHECKPOINT_ROOT`, input image or folder, calibration-selected `--threshold`, non-existing `--output` JSON path.
- **Steps:** Follow `references/inference.md` using `scripts/infer_logxy.py --model <mvr|yolo11s> --modality <thermal|rgb> --checkpoint ... --input ... --threshold <locked_thr> --output ... --device auto` (add `--sahi-tiles full+2x2 --sahi-overlap 0.20` for high-altitude tiny thermal targets, `--visualize-dir` for box overlays, and `--track-wandb --wandb-mode online` for tracked research inference).
- **Expected outputs:** JSON detections file, runtime/memory summary (`ms_per_image`, `peak_memory_bytes`), optional PNG overlays, and online W&B summary when tracked.
- **Validation & stop conditions:** Never overwrite an existing `--output` file; abort if checkpoint hash or modality/architecture does not match `configs/checkpoints.json`.

### 7. `/logxy-cluster infer dino-unet-thermal` (or `dino-unet-rgb`)
- **Prerequisites:** SHA-256 verified `DinoUNetInspired` trainable checkpoint (e.g., `thermal/dino_unet_pseudo_mask_ir400.pt` or a newly trained full-dataset checkpoint) and pretrained DINOv3 backbone.
- **Steps:** Follow `references/inference.md` using `scripts/infer_logxy.py --model dino_unet --modality <thermal|rgb> --checkpoint ... --input ... --threshold <score_thr> --mask-threshold <mask_thr> --output ... --device auto --track-wandb --wandb-mode online`.
- **Expected outputs:** Connected-component bounding boxes in JSON, runtime metrics, optional overlays.
- **Validation & stop conditions:** State explicitly whether the run uses Phase 16C.7 calibrated settings (`mask_threshold=0.50`, `min_area=64`, percentile `0.90`, score threshold calibrated per target domain — `0.3067` FP50 on `val600` and `99.48%` FROC25 in MR-25 AOS consensus) vs. initial uncalibrated Phase 16C.6 (`2.77` `val600` FP). State `test1376` remains untouched.

### 8. `/logxy-cluster evaluate thermal-lora` (or any RGB/thermal/POP/AIResQ/ForestBelongings model)
- **Prerequisites:** Verified checkpoint, locked calibration/evaluation splits, online W&B credentials.
- **Steps:** Follow `references/evaluation.md` using the appropriate verified evaluator (`evaluate_forestpersons_ir_zero_shot.py`, `evaluate_dinov3_mvr_fcos.py`, `evaluate_phase13_yolo11s.py`, `evaluate_phase15_pop.py`, `run_phase16c2_model.py` + `report_phase16c2.py`, or `evaluate_forestbelongings_confusion.py`).
- **Expected outputs:** COCO AP/AP50/AP75/AR@100, locked operating recall/precision/F1/R20/R40/FP-per-image (`0.425` budget), FROC table, latency/memory, W&B run + local tracking export.
- **Validation & stop conditions:** Confirm calibration-only threshold selection (never tuned on test/val) and keep incompatible benchmarks strictly separated.

### 9. `/logxy-cluster prepare-gpu-job` (or `prepare-cpu-job`, `prepare-array-job`)
- **Prerequisites:** Completed cluster discovery (`/logxy-cluster audit`) identifying scheduler, partition/queue, GPU model/VRAM, wall-time limit, and shared vs. scratch paths.
- **Steps:** Follow `references/hpc-execution.md` and customize templates in `configs/hpc/` (`slurm_single_gpu.sh`, `slurm_cpu_eval.sh`, `slurm_array_independent.sh`, or scheduler-agnostic `run_portable_job.sh`).
- **Expected outputs:** Ready-to-review job script(s) with explicit resource requests, `LOGXY_*` exports, environment validation, and mandatory online W&B checks.
- **Validation & stop conditions:** Validate shell syntax (`bash -n`). Never submit jobs without explicit user confirmation and verified resource limits.

### 10. `/logxy-cluster reproduce-best-thermal` (or `reproduce-best-rgb`)
- **Prerequisites:** Confirmed objective (recall vs. FP control vs. localization vs. high-altitude tiny-target coverage) from `references/architecture-selection.md`, verified datasets and checkpoints, online W&B credentials.
- **Steps:**
  1. Consult the Model Selection Matrix in `references/architecture-selection.md` — **do not** pick a single universal winner across incompatible benchmarks.
  2. Verify dataset integrity and checkpoint SHA-256s.
  3. Execute the exact locked evaluation or training + calibration + evaluation workflow for the selected reference system(s):
     - **ForestPersonsIR `val600` & historically exposed `test1376` references:** `thermal_frozen_full_mvr_train1000` (`0.61`; `val600` recall `0.9933`, FP `0.2250`; `test1376` AP `0.3678`, recall `0.8694`, FP `0.4397`), `thermal_lora_full_mvr_train3000` (`0.58`; `val600` recall `0.9983`, FP `0.3650`; `test1376` AP `0.3769`, recall `0.8662`, FP `0.5756`), and `thermal_yolo11s_train1000` (`0.02`; `val600` AP `0.7796`, AP75 `0.9435`, FP `0.4817`; `test1376` AP `0.6172`, AP75 `0.7147`, recall `0.9594`, FP `0.7253`).
     - **High-altitude POP tiny-person coverage (`POP dev200`):** `thermal_mixed_replay_1to1` with `full+2x2` SAHI tiled inference (Phase 16C.5) or `tiles` conditional MV+MM SAHI profile (synthetic high-altitude pilot).
     - **Thermal localization & real AOS consensus (`val600` & `Zenodo 4024677`):** `thermal_dino_unet_pseudo_mask` (`Phase 16C.7` `val600` AP50 `0.9237`, AP75 `0.7938`, R50 `95.50%`, FP50 `0.3067`, `test1376` untouched; real AOS `geometry` consensus `99.48%` FROC25@0.425, `97.50%` LOSO R25, `0.333` FP25, `0.000` empty FP).
- **Expected outputs:** Verified metric summary matching (or compared transparently against) `docs/benchmarks/` and `docs/experiment_registry/experiments.csv`, logged to online W&B.
- **Validation & stop conditions:** Report any metric deviation, hardware difference (CUDA vs. historical MPS), or dataset subset difference explicitly.

### 11. `/logxy-cluster inspect-selection` (and `/logxy-cluster verify-handover`)
- **Prerequisites:** Cloned repository, `PYTHONPATH="$PWD/src:$PWD"`.
- **Steps:**
  1. Read `references/research-continuation.md`, `configs/final_selection/<profile>.json`, and `docs/benchmarks/final_selection_20261213/final_pipeline_routing.csv`.
  2. Run offline handover & selection verification (no GPU, weights, datasets, or W&B needed):
     `python -m pytest -q tests/test_showcase.py tests/test_scientific_review.py tests/test_cluster_handover_tooling.py`
  3. Inspect `reports/wandb_delivery/README.md` (`367` live W&B runs, `116`-sheet workbook audit) and `docs/benchmarks/final_selection_20261213/final_scientific_limitations.csv`.
- **Expected outputs:** Verified routing conditions, external checkpoint requirements, scientific limitations, and green offline checks.
