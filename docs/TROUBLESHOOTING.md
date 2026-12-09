# Troubleshooting

- **CUDA unavailable:** confirm driver visibility with `nvidia-smi`, then that
  the installed PyTorch build reports `torch.cuda.is_available()`. Do not use a
  CPU wheel accidentally.
- **Device mismatch:** pass `--device cuda:N`; explicit unavailable devices now
  fail instead of silently falling back.
- **OOM:** inspect the original protocol before changing batch/image size.
  Gradient accumulation changes are experiment changes unless predeclared.
- **Missing weights:** run checkpoint validation and compare full SHA-256.
- **Missing images:** run dataset validation with `--open-images`; do not infer
  completeness from annotation count alone.
- **Missing feature cache:** frozen cached training needs compatible blocks,
  preprocessing and manifest IDs. Regenerate only from preserved images,
  backbone and configuration; LoRA cannot use detached caches.
- **W&B failure:** set your own project/entity, authenticate with `wandb login`
  or `WANDB_API_KEY`, and verify network/server. Required runs must stop rather
  than proceed untracked.
- **Optional detector import failure:** use its isolated requirements/environment;
  canonical DINOv3 does not require Ultralytics/MMDetection/DEIMv2.
- **Non-determinism:** use the recorded seed and FP32; some GPU kernels may
  remain nondeterministic and must be disclosed.
