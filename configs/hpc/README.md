# LogXY HPC Job Templates

Configurable job templates for running LogXY experiments on external CPU and
CUDA GPU clusters.

## Important Assumptions & Boundaries

- **SLURM is NOT assumed.** Inspect your cluster first (`sinfo`, `qsub`, `bsub`,
  `nvidia-smi`) before choosing a template.
  - Use `slurm_*.sh` only when SLURM (`sbatch`) is detected.
  - Use `run_portable_job.sh` on PBS/Torque, LSF, HTCondor, Kubernetes,
    Apptainer/Singularity, or bare-metal SSH nodes.
- **No hardcoded cluster policies.** Replace `<PARTITION>`, `<ACCOUNT>`,
  `<GRES>`, wall-time, memory, and storage paths with your cluster's verified
  values.
- **Independent parallel jobs first — NO unverified PyTorch DDP.** LogXY does
  **not** implement or validate multi-GPU PyTorch DDP or multi-node distributed
  training. Scale across a 20-node cluster by running **independent experiments
  in parallel** (different models, modalities, seeds, datasets, or ablations,
  each with its own `--output-dir`), using `slurm_array_independent.sh` or
  multiple single-GPU jobs.
- **Mandatory online W&B tracking.** Every template checks that `WANDB_API_KEY`
  or `~/.netrc` is present before launching tracked training/evaluation. Never
  embed API keys in job scripts.
- **FP32 default precision.** Templates run FP32 unless you explicitly pass
  `--precision bf16` or `--precision fp16` on verified CUDA hardware.

## Files

| Template | Purpose |
|---|---|
| `slurm_single_gpu.sh` | Single-GPU CUDA training, inference, or evaluation job under SLURM |
| `slurm_cpu_eval.sh` | CPU-only dataset preparation, validation, manifest creation, or statistical evaluation under SLURM |
| `slurm_array_independent.sh` | SLURM job array launching independent experiments in parallel from a command list file |
| `run_portable_job.sh` | Scheduler-agnostic runner (works under PBS, LSF, containers, or direct shell execution) |

## Quick Adaptation for Non-SLURM Schedulers

- **PBS / Torque (`qsub`):** Add `#PBS -l select=1:ncpus=8:ngpus=1:mem=32gb`
  and `#PBS -l walltime=12:00:00`, then invoke `bash configs/hpc/run_portable_job.sh <command...>`.
- **IBM LSF (`bsub`):** Use `bsub -n 8 -gpu "num=1" -M 32768 -W 12:00 bash configs/hpc/run_portable_job.sh <command...>`.
