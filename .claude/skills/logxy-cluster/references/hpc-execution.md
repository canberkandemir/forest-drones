# CPU, CUDA GPU & Multi-Node HPC Cluster Execution

Never assume the cluster's hardware, GPU count, VRAM, CUDA driver, or job
scheduler. A 20-node cluster does **not** guarantee 20 GPUs or SLURM.

## 1. Mandatory Cluster Discovery Checklist

Before preparing or running any cluster job, discover and report all items below:

```bash
# OS, kernel, CPU cores, and system RAM
uname -a
lscpu 2>/dev/null || sysctl -n machdep.cpu.brand_string hw.ncpu hw.memsize
free -h 2>/dev/null || vm_stat

# NVIDIA GPUs, count, VRAM, driver, and CUDA runtime
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo "NO_NVIDIA_SMI"

# Job scheduler detection (do NOT assume SLURM)
for cmd in sinfo sbatch qsub bsub condor_status kubectl; do
  command -v "$cmd" >/dev/null 2>&1 && echo "SCHEDULER_TOOL: $cmd ($(command -v $cmd))"
done
sinfo -o "%P %a %l %D %t %G %m %c" 2>/dev/null || true

# Environment modules / containers
command -v module >/dev/null 2>&1 && module avail 2>&1 | head -n 40
for rt in apptainer singularity docker podman; do
  command -v "$rt" >/dev/null 2>&1 && echo "CONTAINER_RUNTIME: $rt"
done

# Shared vs. node-local scratch storage and free space
df -h "$PWD" "${LOGXY_DATA_ROOT:-$PWD}" "${LOGXY_OUTPUT_ROOT:-$PWD}" "${TMPDIR:-/tmp}" 2>/dev/null

# Outbound network check for mandatory online W&B & Hugging Face (never print tokens)
python3 -c "import urllib.request; print('WANDB_REACHABLE:', urllib.request.urlopen('https://api.wandb.ai', timeout=5).status)" 2>&1 || echo "WANDB_NETWORK_BLOCKED"

# LogXY runtime & PyTorch CUDA verification
PYTHONPATH="$PWD/src:$PWD" python scripts/logxy_validate.py environment --device auto
```

Report plainly whether:
- Compute nodes have direct outbound HTTPS access to `api.wandb.ai` (if compute
  nodes are air-gapped, check whether a cluster HTTP proxy is required before
  running mandatory online W&B tracking).
- Datasets and checkpoints sit on shared POSIX storage (NFS/Lustre/GPFS) or must
  be staged to node-local scratch (`$SLURM_TMPDIR` / `$TMPDIR`).

## 2. Supported Execution Modes

| Execution Pattern | Implementation Status | Recommended Use Case |
|---|---|---|
| **CPU-only (`--device cpu`)** | Implemented & tested | Validation (`logxy_validate.py`), manifest generation, `Phase 16C.1` / `16C.4` statistical/calibration analysis, lightweight inference smoke tests |
| **Single-GPU CUDA (`--device cuda` or `cuda:0`)** | Implemented & CPU/MPS-tested; **NVIDIA hardware execution pending external verification** | Full-dataset Frozen/LoRA Full-MVR training, `DinoUNetInspired` RGB/thermal training, `YOLO11s` training, SAHI & AIResQ inference |
| **Parallel independent GPU jobs / job arrays** | Supported natively via separate `--output-dir` and `--device cuda:0` per job/task | **Primary multi-node scaling strategy:** run independent models, seeds, modalities, ablations, or dataset evaluations concurrently across nodes/GPUs |
| **Parallel CPU data preprocessing** | Supported (`--workers` in download/prep scripts; `--num-workers` in `DataLoader`) | Fast verified image download, YOLO dataset conversion, on-the-fly thermal Otsu pseudo-mask loading |
| **PyTorch DDP / multi-node distributed training** | **NOT implemented or verified** | **Do not claim DDP or multi-node model-parallel support.** Only Ultralytics YOLO accepts multi-GPU device lists (`--device 0,1`), and even that is unverified in LogXY's wrapper (`select_device` enforces single-device indices) |

## 3. Separate Python Environments

Keep environments separated per `docs/INSTALLATION.md`:
- **Core DINOv3 / Dino U-Net CUDA environment:** Install PyTorch matching the
  verified `nvidia-smi` CUDA driver version from the official PyTorch index,
  then `pip install -r requirements-cuda.txt -r requirements-dev.txt`.
- **YOLO11s environment:** Separate venv using `requirements-yolo.txt` (prevents
  Ultralytics/OpenCV version drift against DINOv3/Transformers).
- **CPU-only / MPS environments:** `requirements-cpu.txt` or `requirements-mps.txt`.
- **Optional external detectors** (e.g., MMDetection / DEIMv2): Keep isolated in
  their own venvs under `experiments/`; never assume CUDA availability validates
  third-party detectors.

## 4. Precision & Memory Policy

- **Default:** `--precision fp32` everywhere (exact numerical reference).
- **Optional CUDA reduced precision:** `--precision bf16` (Ampere/Hopper+ GPUs)
  or `--precision fp16` may be enabled explicitly on CUDA after establishing an
  FP32 baseline. Historical MPS FP16 was unstable and is explicitly blocked.
- **Allocator tuning (optional):** Export `LOGXY_CUDA_ALLOC_CONF=expandable_segments:True`
  if long online LoRA runs fragment VRAM.
- **Recommended VRAM tiers:**
  - `>= 12–16 GB`: Frozen Full-MVR, `YOLO11s`, `DinoUNetInspired` (`256×320` or `384×512`), inference, SAHI.
  - `>= 24 GB`: Long online LoRA Full-MVR (`short_side=672`, including resuming clean-B400 LoRA epoch 6/20) and full-dataset high-res `DinoUNetInspired`.

## 5. Ready-to-Use HPC Templates (`configs/hpc/`)

Never hardcode cluster partition names or account IDs into repository defaults.
Customize the templates in `configs/hpc/`:

- `configs/hpc/slurm_single_gpu.sh`: Configurable single-GPU SLURM batch job
  (sets `LOGXY_*`, validates environment & W&B reachability, executes one
  command with explicit `--output-dir`).
- `configs/hpc/slurm_cpu_eval.sh`: Configurable CPU-only SLURM job for dataset
  preparation, manifest building, validation, or statistical evaluation.
- `configs/hpc/slurm_array_independent.sh`: SLURM job array (`--array=0-N`)
  running independent experiments in parallel from a command manifest file (one
  experiment per line, isolated output directories).
- `configs/hpc/run_portable_job.sh`: **Scheduler-agnostic wrapper** for PBS
  (`qsub`), LSF (`bsub`), HTCondor, Kubernetes, or bare-metal SSH nodes when
  SLURM is absent.

See `configs/hpc/README.md` for exact customization and adaptation rules for
non-SLURM schedulers (PBS `#PBS`, LSF `#BSUB`).

## 6. Wall-Time & Checkpointing Strategy

- Always pass `--resume` compatible output directories (`latest.pt` / `last.pt`
  written atomically every epoch by `train_dinov3_mvr_fcos.py`,
  `train_dinov3_lora_mvr_fcos.py`, and `train_dino_unet.py`) when wall-time
  limits may interrupt full-dataset training.
- On clusters with fast node-local scratch (`$SLURM_TMPDIR`), copy read-only
  datasets/caches to scratch at job start, but write checkpoints and final
  outputs directly to durable shared `$LOGXY_OUTPUT_ROOT` so wall-time eviction
  never loses progress.

## 7. Priority Cluster Research Queue & Scope Transition Notice (Updated 2026-12-13)

> **Active Scope Transition (2026-12-13, per Supervisor Dr. Davide Baroli):**
> HPC cluster training, full-dataset training (`MR-09`, `MR-10`, `MR-11`), memory optimization, quantization, latency optimization, and edge deployment (`MR-14`) are **archived outside active project scope** for the remainder of the internship. The active final sequence is **`MR-22 [DONE] → MR-27A [DONE] → MR-07 [DONE] → MR-28 [DONE] → MR-27B [Next: UAV Camera & AOS Integration] → MR-13 [Final Consolidation] → Final Model/Pipeline Selection → MR-15 [Handover]`**, executing directly on already-local verified AOS datasets (`Zenodo 4024677` + `Zenodo 6382373`, zero new downloads). All cluster scripts, `configs/hpc/*` templates, and historical queue instructions below remain preserved verbatim for external reproduction.

11. **Simultaneous Multi-View & Multi-Modal Fusion (`MR-28`, `COMPLETED` 2026-12-13 on M4 MPS, W&B `pjtfkxn9`, `73`-sheet workbook):** Reproduced Exact Canonical MR-25 bit-for-bit (`0.9750 LOSO R25 / 0.3333 FP25 / 0.9948 FROC25 / 0.000 empty FP`), and proved **`Pipeline 2b` (`Exact MR-25 + Matched N=16 AOS RGB Integral [LoRA MVR]`, `F_rescue` / `E_wbf`)** strictly beats MR-25 on every metric (`LOSO R25 0.9883`, `FP25 0.333`, `FROC25 0.9948`, `AP50 0.556–0.585`, `FROC50 0.287–0.365`, `empty_FP 0.000`), while **`Pipeline 1a` (`MM→MV Box Consensus`)** reaches **`AP50 = 0.9080 / FROC50 = 0.8542 / LOSO R50 = 0.9288 / empty_FP = 0.000`** (`LOSO R25 0.9541`). Confirmed focal-plane depth (`d±0.5`) and verified rig alignment $H_{\text{th}\to\text{rgb}}$ are the dominant geometric levers (`MR-27B`), and `2×2` SAHI stays a high-altitude trigger.

10. **Multi-Modal RGB–Thermal Fusion (`MR-07`, `COMPLETED` 2026-12-13 on M4 MPS, W&B `tirxjvx6`, `71`-sheet workbook):** Evaluated `8` SHA-256-verified fixed checkpoints (`7` symmetric & heterogeneous pairs × `14` methods + Oracle + Method H) on `Zenodo 6382373` (`432` Slice A paired integrals) and `Zenodo 4024677` (`40` calibrated rigid-rig raw vps) under leak-free `6-fold LOSO` at `<= 0.425 FP/image`. Alignment-tolerant WBF (`E_wbf_align_tol`) on heterogeneous `RGB LoRA MVR + Thermal DinoUNet Pseudo` surged `AP50` `+23.1 pp` on Integral (`0.319→0.550`, `FROC50 3.28×`) and `+16.7 pp` on Raw (`0.330→0.497`, `FROC50 1.86×`) (`642:8` & `49:0` IoU wins); Raw `FROC25` rose `+1.04 pp` (`0.865→0.875`) and Integral `LOSO R25` rose `+2.3–3.5 pp` (unimodal thermal still led Integral pooled `FROC25` `0.840` vs `0.810`); training-free early/intermediate fusion (`H1`/`H2`) failed (`-53.7 / -10.9 pp` `FROC25`, `6.3–7.4` empty FP); `MR-28` Pipelines 1–3 prepared.

9. **Official AOS Dataset Comprehensive Audit (`MR-27A`, `COMPLETED` 2026-12-13 on M4 MPS, W&B `230htgy0`, `69`-sheet workbook):** Audited all `13` official `JKU-ICG/AOS` datasets from primary sources; confirmed already-local `Zenodo 4024677` (`3,089` calibrated 1:1 RGB↔T pairs, `0.000 m` offset, `0.8896°` rigid rig, `K_rect`, `1.95M` `COLMAP points3D`, `40` ref vps / `192` GTs) and `Zenodo 6382373` (`4,266` exact RGB↔T integral pairs w/ `100%` identical `.txt` labels) directly enable `MR-07` and `MR-28` with zero new downloads; verified exact sign of $H_{\text{th}\to\text{rgb}} = K_{\text{rect}} R_{\text{rgb}} R_{\text{th}}^T K_{\text{rect}}^{-1}$ (`2.8–4.1 px` residual vs `8.6–12.1 px` inverse sign); proved integral RGB unlocks fixed RGB DINOv3 candidate recall `4.6–4.7×` (`0.146 → 0.667`); and documented that symmetric RGB+T runs cover `YOLO11s` & `Frozen/LoRA Full-MVR FCOS` while `DinoUNetInspired` (no RGB checkpoint) participates via heterogeneous best-per-modality fusion.

Execute independent single-GPU jobs or job arrays (`configs/hpc/slurm_array_independent.sh`) in the canonical priority order from `docs/planning/MASTER_RESEARCH_ROADMAP_2026-12-10.md`:

1. **Core Full-Dataset Training (`MR-09`, `MR-10`, `MR-11`):** Full official `ForestPersons` RGB, full official `ForestPersonsIR` thermal (including multi-sequence calibration for `DinoUNetInspired` prior to single locked `test1376` evaluation), and `clean-B400 LoRA` completion on `>= 24 GB` VRAM.
2. **Joint FCOS + Dino U-Net Multi-Task Study (`MR-23`, prioritized ahead of deferred alternative detectors `MR-12`):**
   - **Stage 1 (`COMPLETED` 2026-12-11 on M4 MPS, W&B `etloizsy`; portable CUDA reproduction `<10 min` on a single `12–16 GB` GPU via `scripts/run_mr23_joint_dino_unet_fcos.py --device cuda`):** Controlled 4-arm `ForestPersonsIR` `train400 / calibration100 / val600` pilot (`test1376` strictly locked) established that **standalone `Arm C` (`DinoUNetInspired` + Otsu thermal pseudo-mask)** beat all single-stage joint `Arm D` variants (`val600 R50 0.9600 @ FP 0.270`, `AP 0.6866`, `AP75 0.8278`, `FROC25/50@0.425 0.995/0.968`) because joint FCOS gradients degraded the shared segmentation decoder (`AP 0.6017`, `FP 0.868`), while auxiliary pseudo-mask supervision strongly boosted `fcos_only` (`AP 0.2056→0.3066`, `FROC50@0.425 0.5117→0.6583`) at zero inference overhead.
3. **Geometric Multi-View Detection-Level Fusion (`MR-25`, `COMPLETED` 2026-12-12 on M4 MPS, W&B `2buwj9cj`; portable CUDA reproduction `<3 min` via `scripts/run_mr25_geometric_multiview_detection.py --device cuda`):** Verified on `40` calibrated AOS `TRAIN+VALID` viewpoints (`TEST` strictly excluded) that wide-aperture (`R=5.5`, `N=8–16`) detection-level consensus (`F_cons_rescue` / `E_proj_wbf`) outperforms both single-view and pose-corrected integral AOS across all `6/6` fixed thermal detectors (`DinoUNet Pseudo 16C.7` `6-fold LOSO R25 0.9750 @ FP 0.333`, pooled `FROC25@0.425 0.9948`; `YOLO11s` rescued from integral blur to `LOSO R25 0.4267` at `N=4`). For cluster/deployment follow-ups, reuse original COLMAP poses (MR-18C GLV pose correction degraded box association) and run sliding-window streaming inference so marginal compute per frame is `1× det_ms + ~3 ms` fusion.
4. **Inverse AOS Temporal Moving-Person Detection (`MR-20A`, `COMPLETED` 2026-12-12 on M4 MPS, W&B `n14ym0om`; portable CUDA reproduction via `scripts/run_mr20a_iaos_moving_person.py --device cuda`):** Verified Zenodo `6966437` (`0` box GT), reproduced ROI-DIRECT IAOS + Radon (`12–19×` faster post-integral Radon), proved IAOS+Radon `W=32` boosts heavily occluded synthetic moving-person `FROC25` (`LoRA 0.000→0.667 @ 0 FP`, `DinoUNet Box 0.611`, `Frozen 0.556`, `Pseudo/ArmC 0.500`), while confirming pure IAOS destroys stationary-person recall (`0.000`) and requires a parallel single-frame/stationary pathway (`E_dual`) and GPU-accelerated Radon/Fourier-slice filtering if deployed real-time.
5. **Through-Foliage Multi-View Tracking (`MR-20B`, `COMPLETED` 2026-12-12 on M4 MPS, W&B `ef2ldz30`; portable CUDA reproduction via `scripts/run_mr20b_through_foliage_tracking.py --device cuda`):** Audited Zenodo `5680949` (`20` independent 10-camera RGB sets / `220` PNGs; `0` videos/calib/GT), verified AOS integral cuts pixel RX clutter `5.9×` and lifts fixed verified RGB detectors (`Frozen/LoRA` `50%/55%→95%` sets w/ det, `YOLO11s` `3.6×` top conf), and proved **`T5_mv_rescue_track`** (`1.40 ms/frame`) outperforms both single-view tracking (`T3_single` `obs_R25 0.4861 / IDF1 0.6148`) and spatial-only `T0_mv_rescue` (`obs_R25 0.8935 / IDF1 0.0420`) with `obs_R25 0.9120 @ FP 0.344`, `obs_IDF1 0.9121`, `obs_HOTA 0.8734`, `obs_MOTA 0.8241`, `IDSW 4`, `100%` reacquisition, and `0.972` stationary recall, while confirming unsupervised `RX+Kalman` fails FP budgets and `T6` DINOv3 crop appearance adds `+6.27 ms/frame` without extra `IDSW` gain on clean multi-view tracks.
6. **Small-Target Adaptive Post-Processing HPO & SAHI (`MR-26` + `MR-26B`, `COMPLETED` 2026-12-12 on M4 MPS, W&B `l84tk8om` & `pf4qou3f`; portable CUDA via `scripts/run_mr26_small_target_hpo.py` & `scripts/run_mr26b_reconciliation_and_sahi.py`):** `MR-26` proved `min_area=64` caused `100%` of the real `IAOS Fig 5` collapse (`0.000→0.950@16px`), confirmed canonical `ForestPersonsIR` presets must be preserved, and showed stationary `Method G` inflates foliage clutter (`empty_FP 4.42→7.50`). `MR-26B` reproduced exact MR-25 bit-for-bit (`pseudo 0.9750 LOSO R25 / 0.3333 FP25 / 0.9948 FROC25 / 0.000 empty FP`), proved matched small-component rescue (`Arms B–E`) does **not** beat exact MR-25 (`A_exact_mr25` stays canonical — use FP32 prob maps, never FP16!), and proved `POP` segmentation SAHI (`2×2` `95–121 ms` / `3×3` `213–223 ms`) slashes `missing_activation` `76–83%` and triples `DinoUNet Pseudo` `FROC25@0.425` (`0.129→0.421`, `70 m R25 0.000→0.325`, `small_R25 0.000→0.347`), doubling full-image `512×640` (`0.201`).
7. **Synthetic Aperture Anomaly Imaging (`MR-21`, `COMPLETED` 2026-12-12 SAAI pilot on M4 MPS, W&B `jxg2kvgq`; Weitefeld Zenodo `15848419` deferred; portable CUDA via `scripts/run_mr21_saai_through_foliage.py`):** Audited Zenodo `7867080` (`6` simulated RGB scenarios only; `0` real/thermal/poses/GT; `integral.png` rank-deficient `cond_raw=inf`, ridge `ε=1e-3` mandatory), reproduced exact canonical MR-25 bit-for-bit (`DinoUNet Pseudo 0.9750 LOSO R25 / 0.9948 FROC25 / 0.000 empty FP`), and proved **do NOT add SAAI reranking or proposal gating onto Exact MR-25** (`+0.0000` recall at `+416 ms/vp`; proposal gating `-14.9 pp`) or onto RGB detectors (RGB RX fired on `97.2%` of `ForestBelongings` clothes and increased `RGB YOLO11s` belonging FPs `+41%`). Use continuous thermal SAAI (`D`, `0.7780` zero-shot LOSO R25) only as a training-free fallback / weak-detector aid, and use anomaly-guided selective `3×3 top-4` SAHI (`-42.8%` latency, `+6.1 pp` FROC25 over `Full_3x3`) or `Full_2x2_plus_FF` (`115.7 ms`, Pareto-best `FROC25 = 0.4539`) on high-altitude single-frame thermal imagery.
8. **AOS Simulation, Occlusion Limits & Search-Coverage Uncertainty (`MR-22`, `COMPLETED` 2026-12-12 bounded pilot on M4 MPS, W&B `9t8ss48p`; portable CUDA & optional Ubuntu 22.04 Apptainer `bostelma/gazebo_sim` workflow at `configs/hpc/mr22_gazebo_sim_cluster.sh`):** Verified `arXiv:2611.04548` (*Predicting Void Points*) has no released code/weights and `bostelma/gazebo_sim` requires Linux+Apptainer; proved `Simple FoV` dangerously masks `64.5%–90.8%` oracle blind spots while passive deployable `U_dep` detects blind spots at `20%–40%` canopy (`AUROC 0.88–0.96`) but breaks down at `≥75%` closed canopy (`AUROC 0.50→0.24`); showed Exact MR-25 leads static occlusion up to `85%–95%` (`83%–100%` misses in oracle blind spots) while `2×2` SAHI rescues orthogonal scale collapse at `70 m` altitude (`0→0.444`), `75°` FoV (`0→0.778`), and standing poses (`0→0.333`); and showed deployable `D_geom_coverage` (`7.96 ms`) tracks Oracle viewpoint selection within `0.4 pp` (`k=8` clear `35.5%` vs `35.9%`), motivating combined **MR-25 (`N=8–12`, `D_geom_coverage`) + `2×2` SAHI** for future CUDA sim-to-real mixed training (`80%` real `ForestPersonsIR` + `20%` Gazebo high-altitude/occluded crops).
   - **Stage 2 (`GATE NOT MET` for single-stage joint replacement):** Do **not** launch single-stage joint RGB or full-dataset Arm D jobs as a replacement for standalone `Arm C` (`MR-10` full-dataset `train_dino_unet.py`). If joint training is revisited on CUDA GPUs, test asymmetric stop-gradient / two-stage decoder preservation and `train1000+` (`20–30` epoch) FCOS schedules before any locked test evaluation.
3. **Full `WiSARDv1` (`MR-05`, `MR-06`):** Independent flight-disjoint RGB & thermal detection/adaptation (storage-gated `>= 110 GiB`; pixel/feature fusion remains blocked by Stage W0 alignment audit).
4. **Deferred Alternative Detector Families (`MR-12`):** `DEIMv2-L`, `RT-DETR-L`, `D-FINE-S`, `DETR-R50`, `DCN Faster R-CNN`, `RF-DETR-S` remain deferred behind `MR-09`–`MR-11` and `MR-23`.
