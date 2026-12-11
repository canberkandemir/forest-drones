# LogXY — Claude Code & HPC Cluster Quick-Start Guide

This self-contained guide enables an external researcher (e.g., Dr. Davide
Baroli running on a 20-node computing cluster) to fork the LogXY repository,
configure a portable CPU/CUDA environment, and run both historical benchmark
reproductions and full-dataset experiments autonomously using Claude Code —
with zero dependency on the original author's MacBook or prior chat history.

- **Repository:** `https://github.com/canberkandemir/forest-drones`
- **Repository instructions:** [`CLAUDE.md`](../CLAUDE.md) and [`AGENTS.md`](../AGENTS.md)
- **Claude Code skill:** [`.claude/skills/logxy-cluster/SKILL.md`](../.claude/skills/logxy-cluster/SKILL.md)
- **Canonical Master Research Roadmap (2026-12-10):** [`docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md`](planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md)
- **Checkpoint transfer inventory (exact sizes & hashes):** [`docs/CHECKPOINT_TRANSFER_INVENTORY.md`](CHECKPOINT_TRANSFER_INVENTORY.md)
- **MALA / HPO & WiSARD / AOS audits:** [`mala_hyperopt_feasibility_audit_2026-12-10.md`](reports/mala_hyperopt_feasibility_audit_2026-12-10.md) · [`wisard_and_aos_literature_audit_2026-12-10.md`](reports/wisard_and_aos_literature_audit_2026-12-10.md)

---

## Step 1 — Fork and Clone the Repository

1. Fork `https://github.com/canberkandemir/forest-drones` into your own GitHub
   account or lab organization.
2. Clone your fork onto the cluster's shared filesystem:

```bash
git clone https://github.com/<your-org-or-user>/forest-drones.git logxy
cd logxy
```

---

## Step 2 — Open the Repository in Claude Code

Launch Claude Code from the repository root (`logxy/`). Claude Code
automatically reads:
- `CLAUDE.md` (which delegates project rules to `AGENTS.md`), and
- `.claude/skills/logxy-cluster/SKILL.md` (plus its 8 on-demand reference files
  under `.claude/skills/logxy-cluster/references/`).

---

## Step 3 — Activate the LogXY Skill & Audit the Cluster

Start with a read-only hardware, scheduler, and storage audit (never assume
SLURM or 20 GPUs before probing):

```text
/logxy-cluster audit
```

Claude will detect and report OS, CPU cores, RAM, NVIDIA GPUs/VRAM/driver/CUDA,
job scheduler (`sinfo`/`sbatch`, `qsub`, `bsub`, or none), modules/containers,
shared vs. node-local scratch space, and outbound HTTPS reachability for
mandatory online Weights & Biases tracking.

---

## Step 4 — Configure Portable Environments and Paths

Create separate Python environments (Python 3.11–3.13) for core DINOv3/Dino
U-Net workloads and Ultralytics YOLO11s, matching your cluster's verified CUDA
driver version from Step 3 (see [`docs/INSTALLATION.md`](INSTALLATION.md)):

```bash
# Core DINOv3 / Full-MVR / DinoUNetInspired CUDA environment
python3 -m venv .venv-cuda
source .venv-cuda/bin/activate
python -m pip install --upgrade pip
# Install PyTorch matching `nvidia-smi` CUDA version from https://pytorch.org/get-started/locally/
python -m pip install -r requirements-cuda.txt -r requirements-dev.txt

# Separate YOLO11s environment (avoids Ultralytics/Transformers version drift)
python3 -m venv .venv-yolo
source .venv-yolo/bin/activate
python -m pip install --upgrade pip
# Install matching PyTorch, then:
python -m pip install -r requirements-yolo.txt
```

Export portable roots pointing **outside Git** (adapt to your shared storage;
see [`.env.example`](../.env.example)):

```bash
export PYTHONPATH="$PWD/src:$PWD"
export LOGXY_DATA_ROOT="/shared/logxy/data"
export LOGXY_OUTPUT_ROOT="/shared/logxy/outputs"
export LOGXY_CHECKPOINT_ROOT="/shared/logxy/checkpoints"
export LOGXY_FEATURE_CACHE_ROOT="$LOGXY_OUTPUT_ROOT/feature_cache"
export LOGXY_EXPERIMENT_TRACKING_ROOT="$LOGXY_OUTPUT_ROOT/experiment_tracking"

# Mandatory online Weights & Biases (use your own authorized account/team)
export WANDB_ENTITY="<your-wandb-entity>"
export WANDB_PROJECT="logxy"
wandb login   # or export WANDB_API_KEY via secret manager — never commit keys

# Hugging Face auth for gated DINOv3 weights and ETRI datasets
huggingface-cli login   # or export HF_TOKEN
```

---

## Step 5 — Prepare Datasets (Historical Subsets or Full Official Splits)

No dataset files are stored in Git. Ask Claude:

```text
/logxy-cluster prepare-data ForestPersonsIR
```

Supported dataset roles (full details in
[`.claude/skills/logxy-cluster/references/dataset-preparation.md`](../.claude/skills/logxy-cluster/references/dataset-preparation.md)):

- **ForestPersons (RGB, gated HF `etri/ForestPersons`):** Full official images
  via `scripts/create_forestpersons_full_manifest.py` +
  `scripts/download_forestpersons_subset_verified.py`, then non-overlapping
  `train_full_core` / `calibration_disjoint` / `val_official` / `test_official`
  manifests via `scripts/prepare_full_dataset_manifests.py --dataset forestpersons`.
- **ForestPersonsIR (Thermal, gated HF `etri/ForestPersonsIR`):** Historical
  nested subsets (`400/1000/3000` + `test1376`) via
  `prepare_forestpersons_ir_{pilot,scaling,test}.py`, OR full official
  sequence-disjoint manifests via `prepare_full_dataset_manifests.py --dataset forestpersons_ir`.
- **POP (High-altitude Thermal):** Official archive (SHA-256 verified) via
  `prepare_phase16a5_pop.py` (historical) or `prepare_full_dataset_manifests.py --dataset pop`
  (full official `F1–F12` train, `F13–F14` cal, `F15–F16` dev, `T1–T3` protected test).
- **ForestBelongings (RGB confusers, gated HF):** Conservative false-positive
  attribution only — **never** use as verified negative training data.
- **AIResQ (`AIResQ_Benchmark.zip` from Zenodo `17405074`):** Independent
  zero-shot thermal evaluation only (1,988 images) — **never** train on AIResQ.

**Split integrity rule:** Never merge `train`, `calibration`, `val`, and `test`
into a single training split, and never tune thresholds on `val` or `test`.

---

## Step 6 — Obtain and Verify Trained Checkpoints

Cloning GitHub does **not** include trained weights. Obtain the checkpoint
bundle through the approved encrypted transfer channel, place files under
`$LOGXY_CHECKPOINT_ROOT` using the relative paths in
[`configs/checkpoints.json`](../configs/checkpoints.json), and verify every
SHA-256 hash:

```bash
# Verify the 7 core RGB/thermal/YOLO/POP checkpoints
python scripts/logxy_validate.py checkpoints \
  --manifest configs/checkpoints.json \
  --checkpoint-root "$LOGXY_CHECKPOINT_ROOT" \
  --tier core

# Or verify all 11 core + extended checkpoints (including mixed replay & Dino U-Net pilots)
python scripts/logxy_validate.py checkpoints \
  --manifest configs/checkpoints.json \
  --checkpoint-root "$LOGXY_CHECKPOINT_ROOT" \
  --tier all
```

Separately transferable artifacts not stored in Git:
1. Trained checkpoints listed in `configs/checkpoints.json` (plus optional
   interrupted `clean_b400_lora_epoch6_latest.pt` if resuming on ≥24 GB GPU).
2. Upstream pretrained `facebook/dinov3-vits16-pretrain-lvd1689m` (fetched from
   Hugging Face with authorized token) and pretrained `yolo11s.pt`.
3. Approved datasets under `$LOGXY_DATA_ROOT`.

---

## Step 7 — Run Full Environment & Config Validation

```bash
python scripts/logxy_validate.py environment --device auto
python scripts/logxy_validate.py config --config configs/portable.example.json
python scripts/logxy_validate.py dataset \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons/images" \
  --manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/train_full_core.json" \
  --disjoint-from "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/val_official.json" \
  --open-images
```

---

## Step 8 — Run a Tracked Inference Smoke Test

Test single-image or small-folder inference with a verified checkpoint, box
visualization, runtime measurement, and mandatory online W&B tracking:

```bash
python scripts/infer_logxy.py \
  --model mvr --modality thermal --device auto --precision fp32 \
  --checkpoint "$LOGXY_CHECKPOINT_ROOT/thermal/frozen_full_mvr_train1000.pt" \
  --input "$LOGXY_DATA_ROOT/forestpersons_ir/pilot_400_100_600_20261110/images/<sample_seq>/<sample>.png" \
  --threshold 0.61 --nms-threshold 0.50 --short-side 672 \
  --output "$LOGXY_OUTPUT_ROOT/smoke/thermal_frozen_smoke.json" \
  --visualize-dir "$LOGXY_OUTPUT_ROOT/smoke/vis" \
  --track-wandb --wandb-mode online
```

Or ask Claude: `/logxy-cluster infer thermal-frozen` (or `infer dino-unet-thermal`).

---

## Step 9 — Reproduce the Strongest Thermal and RGB Reference Models

Use Claude or the verified commands directly (benchmarks kept strictly
separate — see [`architecture-selection.md`](../.claude/skills/logxy-cluster/references/architecture-selection.md)):

- **Best verified RGB reference (`ForestPersons holdout1200`):**
  `rgb_yolo11s_train5000` (`AP 0.5710`, `AP75 0.6247`, `Recall 0.9062`, `FP 0.3367`)
  alongside canonical `rgb_frozen_full_mvr` (`AP 0.3628`) and `rgb_lora_full_mvr` (`AP 0.3660`).
- **Best verified thermal references (`ForestPersonsIR val600` & exposed `test1376`):**
  - `val600`: `thermal_lora_full_mvr_train3000` (`Recall 0.9983`, `FP 0.3650`),
    `thermal_frozen_full_mvr_train1000` (`Recall 0.9933`, `FP 0.2250`), and
    `thermal_yolo11s_train1000` (`AP 0.7796`, `AP75 0.9435`, `Recall 0.9933`, `FP 0.4817`).
  - `test1376` (none met `<=0.425` FP/img): `thermal_yolo11s_train1000`
    (`AP 0.6172`, `AP75 0.7147`, `Recall 0.9594`, `FP 0.7253`),
    `thermal_frozen_full_mvr_train1000` (`AP 0.3678`, `Recall 0.8694`, `FP 0.4397`),
    and `thermal_lora_full_mvr_train3000` (`AP 0.3769`, `Recall 0.8662`, `FP 0.5756`).
- **Best thermal localization research pilot (`ForestPersonsIR val600`):**
  `thermal_dino_unet_pseudo_mask` (`AP 0.6809`, `AP75 0.8119`,
  `FROC IoU75@0.425 0.8667`; calibration FP transfer `2.77/img` remains open —
  **not deployment-ready**).
- **Best high-altitude tiny-person thermal coverage (`POP dev200`):**
  `thermal_mixed_replay_1to1` with `--sahi-tiles full+2x2 --sahi-overlap 0.20`
  (tiny `<32px` IoU50 coverage `96.8%`, `AP75 0.1990`).

Ask Claude: `/logxy-cluster reproduce-best-thermal` or `/logxy-cluster evaluate thermal-lora`.

---

## Step 10 — Prepare CPU and GPU Cluster Jobs

Ask Claude:

```text
/logxy-cluster prepare-gpu-job
```

Templates in [`configs/hpc/`](../configs/hpc/README.md):
- `configs/hpc/slurm_single_gpu.sh` — single-GPU CUDA training/evaluation under SLURM.
- `configs/hpc/slurm_cpu_eval.sh` — CPU-only prep/validation/statistical evaluation under SLURM.
- `configs/hpc/slurm_array_independent.sh` — parallel independent GPU experiments across cluster nodes via SLURM job arrays.
- `configs/hpc/run_portable_job.sh` — scheduler-agnostic wrapper for PBS (`qsub`), LSF (`bsub`), containers, or bare-metal nodes.

*Note: PyTorch DDP / multi-node model-parallel training is **not** implemented
or verified in LogXY. Use independent parallel jobs/arrays across the 20-node
cluster.*

---

## Step 11 — Run Full-Dataset Training & Priority Cluster Experiments

High-priority experiments well-suited for the cluster (all commands in
[`training.md`](../.claude/skills/logxy-cluster/references/training.md)):

1. **Full-dataset thermal & RGB `DinoUNetInspired`** via `scripts/train_dino_unet.py`
   (multi-sequence calibration + locked test evaluation, solving the Phase 16C.6
   single-sequence FP calibration bottleneck).
2. **Full-dataset Frozen & LoRA `Full-MVR FCOS`** via
   `scripts/train_dinov3_mvr_fcos.py` and `scripts/train_dinov3_lora_mvr_fcos.py`
   (plus resuming the interrupted clean-B400 LoRA epoch 6/20 run on ≥24 GB GPU).
3. **`MR-23` — Joint FCOS Detection and Dino U-Net Segmentation with Thermal Pseudo-Mask Supervision**
   (prioritized ahead of deferred alternative detectors in `MR-12`): controlled
   4-arm comparison on matched `ForestPersonsIR` `train400 / calibration100 / val600`
   with frozen DINOv3, identical budgets/seeds, and `L_total = L_FCOS + lambda_seg * L_segmentation`
   (Arms 1–4 runnable in parallel via `configs/hpc/slurm_array_independent.sh`),
   conditionally extending to RGB and full-dataset CUDA training if the thermal
   pilot is promising (keeping `test1376` and existing checkpoints untouched).
4. **Full-dataset RGB & Thermal `YOLO11s`** via `scripts/train_phase13_yolo11s.py`
   and `scripts/train_phase16a6_thermal_yolo.py` (inside `.venv-yolo`).
5. **Full-dataset POP domain adaptation + SAHI** and **AIResQ zero-shot thermal
   evaluation** (`scripts/run_phase16c2_model.py`).

---

## Step 12 — Review Local Outputs and Weights & Biases Results

- Local JSON/CSV metrics, confusion summaries, and tracking records are written
  under `$LOGXY_OUTPUT_ROOT` and `$LOGXY_EXPERIMENT_TRACKING_ROOT`.
- Online runs appear immediately under `https://wandb.ai/<WANDB_ENTITY>/<WANDB_PROJECT>`
  with aggregate losses, COCO/FROC tables, latency, and peak GPU memory (never
  images, raw predictions, or weights).
- Verify that every W&B dashboard panel renders cleanly, and record completed
  milestones in `PROGRESS.md` and `docs/experiment_registry/experiments.csv`.
