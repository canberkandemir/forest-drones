# NVIDIA GPU Reproduction

1. Fork the repository, clone your fork, and add the project repository as
   `upstream`; synchronize with `git fetch upstream` and a normal merge/rebase
   policy agreed with your team (never force-push shared history).
2. Create an isolated environment and install a driver-compatible CUDA PyTorch
   build from the official selector, then `requirements-cuda.txt` and
   `requirements-dev.txt`.
3. Export `PYTHONPATH`, the five `LOGXY_*` roots, and your own W&B
   project/entity. Authenticate without storing secrets in Git.
4. Run `logxy_validate.py environment --device cuda:0`.
5. Obtain authorized datasets and project checkpoints separately; validate
   manifests and SHA-256 hashes.
6. Run `infer_logxy.py` on one image with the checkpoint's recorded threshold.
7. Reproduce the matching calibration/evaluation protocol before training.
8. Reproduce Frozen cached-feature training, then online LoRA only when image
   data and initial-head provenance are verified.

Use `--device cuda:N` for another GPU. Start in FP32. The repository does not
silently enable AMP; CUDA FP16/BF16 needs a separately approved correctness
comparison. Reduce image/batch size or gradient accumulation only for a new
experiment—historical reproduction budgets must remain unchanged.

GPU opportunities, not completed GPU results: clean-B400 LoRA continuation,
full-dataset `ForestPersons` / `ForestPersonsIR` core training (`MR-09`–`MR-11`),
**`MR-23` joint FCOS + Dino U-Net segmentation with thermal pseudo-mask
supervision** (controlled 4-arm thermal pilot followed by conditional RGB and
full-dataset CUDA scaling, prioritized ahead of deferred alternative detectors),
and deferred external baselines (`MR-12`: thermal YOLO train3000, DEIMv2, and
published DETR/Deformable Faster R-CNN adapters). DEIMv2 and MMDetection have
additional environment/version/operator requirements; CUDA availability alone
does not clear them.

See `docs/TROUBLESHOOTING.md`. Real CUDA execution is pending external
verification because repository preparation was performed on Apple hardware.
