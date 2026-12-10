# Troubleshooting & Failure Gates

## 1. Environment & CUDA Issues

- **`Requested cuda, but CUDA is unavailable` or driver mismatch:**
  - Verify `nvidia-smi` succeeds on the **compute node** (login nodes often lack
    GPUs — never debug CUDA availability on a GPU-less login node).
  - Reinstall PyTorch matching the compute node's NVIDIA driver CUDA version
    from the official PyTorch wheel index before `requirements-cuda.txt`.
- **`FP16 is enabled only for CUDA` or `BF16 is enabled only for CUDA`:**
  - Use `--precision fp32` on CPU and Apple MPS (historical MPS FP16 was
    numerically unstable and is explicitly blocked by `validate_precision`).
- **CUDA Out-of-Memory (OOM) during LoRA or high-res `DinoUNetInspired`:**
  - First export `LOGXY_CUDA_ALLOC_CONF=expandable_segments:True`.
  - For new full-dataset runs (not historical reproductions), reduce
    `--batch-size` (in `train_dino_unet.py`) or increase `--gradient-accumulation`
    (in `train_dinov3_lora_mvr_fcos.py`).
  - Long online LoRA at `short_side=672` is recommended on **≥24 GB VRAM**.

## 2. Hugging Face & Upstream Backbone Access

- **`401 Unauthorized` / `GatedRepoError` for `facebook/dinov3-vits16-pretrain-lvd1689m` or ETRI datasets:**
  - Accept the upstream license on Hugging Face with an authorized account and
    export `HF_TOKEN` (or run `huggingface-cli login`).
  - On air-gapped compute nodes, pre-populate `HF_HOME` on shared storage from a
    transfer/login node and pass `--local-files-only` where supported.

## 3. Weights & Biases Failures

- **`ExperimentTracker.start` fails with network/auth error:**
  - **Do not** silently switch to `--wandb-mode offline`.
  - Verify `WANDB_API_KEY`, `WANDB_ENTITY`, and `WANDB_PROJECT`.
  - On restricted HPC compute nodes, check if an institutional outbound proxy
    (`HTTPS_PROXY` / `HTTP_PROXY`) is required to reach `https://api.wandb.ai`.
    If compute nodes have zero internet access even via proxy, stop and ask the
    cluster administrator or supervisor before proceeding.

## 4. Checkpoint, Manifest & Resume Mismatches

- **`validate_checkpoints` fails with missing extended files:**
  - If only the 7 core checkpoints were transferred, run
    `python scripts/logxy_validate.py checkpoints --manifest configs/checkpoints.json --checkpoint-root "$LOGXY_CHECKPOINT_ROOT" --tier core`.
  - Any SHA-256 mismatch is a **hard stop** — re-transfer the corrupted file.
- **`Resume ... differs` error (`train_dinov3_mvr_fcos.py`, `train_dinov3_lora_mvr_fcos.py`, `train_dino_unet.py`):**
  - Resume guards intentionally abort if `manifest_sha256`, `arm`, `seed`,
    `lr`, `image_size`, or `lora_config` changed. Inspect `run_config.json` in
    the checkpoint directory and pass the exact matching flags, or start a fresh
    run in a new `--output-dir`.
- **Thermal LoRA `train1000` vs `train3000` naming confusion:**
  - Historical manifests once used a `train1000` alias for the Thermal LoRA
    checkpoint; its verified provenance is `train3000` (`thermal_lora_full_mvr_train3000`,
    SHA-256 `1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383`,
    locked source threshold `0.58`).

## 5. YOLO & External Detector Isolation

- **`ModuleNotFoundError: No module named 'ultralytics'`:**
  - YOLO11s intentionally uses a separate virtual environment installed with
    `requirements-yolo.txt`. Activate the YOLO venv for `train_phase13_yolo11s.py`,
    `train_phase16a6_thermal_yolo.py`, `evaluate_phase13_yolo11s.py`, and
    `infer_logxy.py --model yolo11s`.

## 6. Model-Specific Scientific Caveats

- **`DinoUNetInspired` high FP/image after single-sequence calibration:**
  - In Phase 16C.6, calibrating on single-sequence `cal100` (`seq 056`) chose
    `mask_threshold=0.30, score_threshold=0.60`, causing fragmented components
    (`2.77` FP/image) on `val600` despite `AP 0.6809 / AP75 0.8119`. When
    running full-dataset `train_dino_unet.py`, use a multi-sequence disjoint
    calibration split and inspect both `fp_per_image` and `--min-area` before
    evaluating on locked test splits.
- **Non-SLURM clusters:**
  - If `sbatch` is not present, do **not** run SLURM scripts directly; wrap the
    command with `configs/hpc/run_portable_job.sh` inside a PBS (`#PBS`), LSF
    (`#BSUB`), or container job descriptor appropriate to the detected scheduler.
- **Refusing to overwrite output directories:**
  - Maintained LogXY scripts intentionally raise `FileExistsError` if
    `--output` or `--output-dir` already exists (unless `--resume` is passed).
    Choose a fresh versioned output directory rather than deleting prior results.
