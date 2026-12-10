# AIResQ thermal transfer — historical acquisition protocol

The user subsequently authorized acquisition. The archive passed verification and all three evaluations completed. See the [final report](phase16c2_airesq_locked_transfer_2026-12-10.md).

Execution phase 16C.2 corresponds to historical planning item 16C.4. The official benchmark record credits Johannes Büttner, specifies CC BY 4.0, and describes 1,988 real SAR drone images at 640 × 512 pixels. The first release is dated 2025-10-21. Its only archive is AIResQ_Benchmark.zip, 1,609,176,235 bytes, published MD5 6a7e8920ee62c6c8234e0f08e631410a. [Zenodo record](https://zenodo.org/records/17405074)

The local data directory, Downloads and indexed filename search yielded no benchmark archive. The Phase 16C roadmap requires acquisition approval. After approval, store the official archive under `$LOGXY_DATA_ROOT/airesq/` and run `python scripts/verify_phase16c2_archive.py` to verify length, digest and member CRCs and record SHA-256. The archive inspection must establish modality, annotation coordinates, missing versus explicit empty labels and overlap before defining eligible images.

| Reference system | Verified SHA-256 | Source threshold | Source AP val600 / test1376 |
|---|---|---:|---:|
| Frozen train1000 | 62f8b89a78b3db1c9a4621098c22a1ea8a8e61940559e3e4c5728b968c3e6650 | 0.61 | .5435 / .3678 |
| LoRA train3000 | 1c9b9d142676e51e88098d3f3c44ed7296e0d39d60eaa14357c69bf81d30e383 | 0.58 | .5780 / .3769 |
| YOLO11s train1000 | 92258ecd8701c4f252e780ad55cfac4513cfab0d573dc6081b981b298f2e9245 | 0.02 | .7796 / .6172 |

The canonical manifest labels the LoRA alias train1000. The digest matches the actual train3000_lora_r4_steps750/final.pt and Phase 15 transfer configuration. Use the training-run provenance. Historical source diagnostics and pose/visibility denominators remain in the thermal benchmark reports.

Prespecify descriptive IoU50/75 FROC at .15/.25/.35/.425 FP/image. With verified acquisition IDs use 2,000 paired acquisition-bootstrap draws (seed 20261209) for AP75 and locked recall differences across reference systems. Otherwise report descriptive results and group limitations. Target-domain metrics, gallery and W&B inference run await verified inputs.
