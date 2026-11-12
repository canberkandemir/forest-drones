# AOS Canonical Integral-Image Detection Pilot

Date: 2026-10-31
Status: completed frozen zero-shot pilot; no training or geometry reconstruction.

## Dataset verification

The downloaded AOS integral release contains 19,224 PNGs: 9,612 RGB and
9,612 thermal products. The canonical no-AHE selection contains exactly one
`rot000_fpH0.00_rx0.0_ry0.0` product per scene: 7 TRAIN scenes, 1 VALID scene
and 10 TEST scenes, for 18 unique samples and 99 people. RGB/thermal stems and
labels are paired; labels are category 0, normalized YOLO `cx cy width height`
and decode directly into the 512x512 integral-image frame. The other products
vary focal-plane/rotation/AHE settings and are overlapping renderings, not
independent observations; they were not included.

## Frozen protocol

| Model | Checkpoint | Input | Frozen threshold | NMS |
|---|---|---:|---:|---:|
| YOLO11s | `outputs/yolo11_finetune/train_runs/yolo11s_forestpersons_train5000_seed20261012_img640_b8_e50/weights/best.pt` | 640 | 0.04 | 0.50 |
| DINOv3 LoRA FCOS | `outputs/dinov3_lora/train5000_seed20261012_r4_qv_fcosinit_e2_rerun1/dinov3_lora_fcos.pt` | short side 672 | 0.55 | 0.50 |

Both are ForestPersons-trained checkpoints evaluated zero-shot on AOS
integral images. The model-specific preprocessing is unchanged. Predictions
were generated at floor 0.001 and filtered only for the documented operating
threshold. No AOS threshold tuning was performed.

## Results: all 18 canonical samples

| Model | Images/GT | TP | FP | FN | Recall | Precision | FP/image | AP | AP50 | AP75 | AR@100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | 18/99 | 6 | 29 | 93 | 0.0606 | 0.1714 | 1.6111 | 0.0128 | 0.0380 | 0.0014 | 0.0616 |
| DINOv3 LoRA FCOS | 18/99 | 3 | 27 | 96 | 0.0303 | 0.1000 | 1.5000 | 0.0063 | 0.0334 | 0.0002 | 0.0444 |

### Official TEST-only subset

| Model | Images/GT | Recall | FP/image | AP | AP50 | AP75 | AR@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLO11s | 10/57 | 0.0526 | 0.5000 | 0.0218 | 0.0548 | 0.0000 | 0.0316 |
| DINOv3 LoRA FCOS | 10/57 | 0.0351 | 1.2000 | 0.0072 | 0.0357 | 0.0005 | 0.0474 |

The DINO TEST-only values exactly reproduce the prior saved 10-image AOS
zero-shot result, validating image IDs, label decoding and evaluation. The
TRAIN/VALID samples are reported separately in the machine-readable outputs;
they are not an independent held-out benchmark.

## Decision

The pilot is valid for a bounded zero-shot integral-image transfer check, but
the effective sample size is 18 scene products and the VALID split is one
scene. Do not expand to 100 augmented variants and call them independent.
The present results do not justify a larger integral-image benchmark unless a
specific modality question requires all augmented products; any such run must
keep official splits separate and predeclare thresholds. Suggested GO criteria
for a future frozen comparison are: fixed predeclared thresholds, all 10 TEST
scenes untouched, exact label pairing, AP50/AR@100 and recall reported
together, and a positive recall gain without FP/image increasing by more than
0.25 over the comparator. No model currently meets a claim of generalization
improvement from this pilot.

## Artifacts

- Script: `scripts/evaluate_aos_integral_pilot.py`
- YOLO: `outputs/aos/integral_pilot_canonical18_20261031/yolo_run1/`
- DINO: `outputs/aos/integral_pilot_canonical18_20261031/dino_run1/`
- Each arm contains `manifest.json`, `metrics.json`, `predictions.json` and
  `raw_predictions_xyxy.json`.
