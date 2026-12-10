# Dataset Preparation (Historical Subsets & Full Official Splits)

All datasets live **outside Git** under `LOGXY_DATA_ROOT`. Never fabricate
download URLs, never bypass upstream license/access gates, and **never combine
`train`, `calibration`, `val`, and `test` partitions into a single training
dataset**.

## 1. Dataset Inventory & Access Rules

| Dataset | Modality | Official Source | Access / Gate | Allowed Roles | Strict Prohibitions |
|---|---|---|---|---|---|
| **ForestPersons** | Aerial RGB | `etri/ForestPersons` (Hugging Face) | Gated dataset; approved HF account/token required | Full or subset training, disjoint calibration, validation (`holdout1200` / official `val`), official `test` | Preserve visibility (`20/40/70/100`) and pose metadata; never tune thresholds on `val`/`test` |
| **ForestPersonsIR** | Aerial Thermal | `etri/ForestPersonsIR` (Hugging Face, pinned rev `19ae63eadbaabf83e72ac499be3f9fb554f287a1`) | Gated dataset; approved HF account/token required | Full or subset (`400/1000/3000`) training, disjoint calibration (`seq 056`), `val` (`052/073/077`), locked `test1376` (`055/076/084`) | Strict sequence-disjoint splits; never train on `056`, `val`, or `test1376` |
| **ForestBelongings** | Aerial RGB (confusers) | `etri/ForestBelongings` (Hugging Face, rev `380f4c82be633135bd73dcc477efa928d5738842`) | Gated dataset | Conservative false-positive / confuser attribution only | **NEVER treat as verified person-free negative training data** (images may contain unannotated or annotated people) |
| **POP** (Song et al.) | High-altitude Thermal | Official POP archive (expected SHA-256 `14e7c4ddffe6555de1da9033217a7d95981fa1bc63f9cd6a514c348e593741cf`) | Official dataset download | Target-domain adaptation (`F1`–`F12`), calibration (`F13`–`F14`), dev (`F15`–`F16`), protected test (`T1`–`T3`, 900 imgs) | Never train or tune thresholds on `T1`–`T3` (`protected_test900`) |
| **AIResQ** | Aerial Thermal | Zenodo record `https://zenodo.org/records/17405074` (`AIResQ_Benchmark.zip`, `1,609,176,235` bytes, MD5 `6a7e8920ee62c6c8234e0f08e631410a`) | Open Zenodo benchmark archive (benchmark zip only, not training set) | **Independent zero-shot thermal evaluation ONLY** (1,988 images) | **NEVER train or select thresholds on AIResQ** |
| **WiSARD** | Wilderness UAV RGB + Thermal (LWIR) | Official UW page `https://sites.google.com/uw.edu/wisard/` (Broyles et al., IROS 2022) | Explicit download approval required (~40.54 GB full `WiSARDv1`, ~971.6 MB 1-flight sample); verify imagery license in archive | Cross-dataset zero-shot, flight-disjoint calibration/fine-tuning, alignment-gated RGB–thermal fusion (15,453 synced pairs) | **NEVER assume temporal sync equals pixel-level alignment**; never use 1-flight sample as generalization benchmark; never fabricate visibility labels |
| **AOS** (Airborne Optical Sectioning) | UAV Raw & Integral RGB + Thermal | Zenodo `https://zenodo.org/records/4024677` (`RAW_lowresRGB.zip` 4.52 GB local, `YOLO.zip` 7.96 GB w/ labeled single+integral thermal), `https://zenodo.org/records/6382373` (`Integral Images.zip` 5.03 GB local), `https://zenodo.org/records/10450971` (MIT fusion `Code.zip`), `https://github.com/JKU-ICG/AOS` (Flight `F0` DEM + `LFR_SIMPLE`) | Datasets CC BY 4.0; `YOLO.zip` & `10450971` code MIT; `JKU-ICG/AOS` `LFR` code non-commercial | Integral-image evaluation (18 scenes, 9,612 pairs), `YOLO.zip` single-vs-integral thermal benchmark, `F0` DEM optical HPO; 17-flight raw-RGB multi-view still gated | **NEVER mix raw-view and integral-frame metrics**; do not redownload verified local archives; see `docs/planning/AOS_RESEARCH_EXTENSION_2026-12-10.md` |

## 2. Expected Directory Structures

```text
$LOGXY_DATA_ROOT/
  forestpersons/
    annotations/{train.json, val.json, test.json}
    images/<sequence_or_folder>/<file>.jpg
    manifests/
  forestpersons_ir/
    official/annotations/{train.json, val.json, test.json}
    pilot_400_100_600_20261110/{annotations,images,manifests}/
    scaling_train3000/{annotations,images,manifests}/
    official_test_1376_20261110/{annotations,images,manifests}/
    full_official/{annotations,images,manifests}/
  forestbelongings/
    annotations/
    images/
  pop_song_2024/
    POP.zip
    extracted/POP/{train,val,test}/{Annotations,JPEGImages}/
    phase16a5_adaptation_20261126_v2/{annotations,images,manifests}/
  airesq_benchmark/
    AIResQ_Benchmark.zip
```

## 3. ForestPersons (RGB): Historical Subsets & Full Official Dataset

### A. Full official image manifest + verified parallel download
```bash
# 1. Build manifest of all official train/val/test images from local COCO annotations
python scripts/create_forestpersons_full_manifest.py \
  --root "$LOGXY_DATA_ROOT/forestpersons" \
  --splits train val test \
  --output "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official_all.json"

# 2. Download verified images in parallel (requires approved HF auth)
python scripts/download_forestpersons_subset_verified.py \
  --manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official_all.json" \
  --image-root "$LOGXY_DATA_ROOT/forestpersons/images" \
  --workers 16

# 3. Generate non-overlapping full train_core / disjoint calibration / official val / official test manifests
python scripts/prepare_full_dataset_manifests.py \
  --dataset forestpersons \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons" \
  --calibration-fraction 0.05 \
  --seed 20261210 \
  --output-dir "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official"
```

### B. Historical subset manifest (e.g., `train5000` or `clean_train400`)
```bash
python scripts/create_forestpersons_train_subset.py \
  --annotations "$LOGXY_DATA_ROOT/forestpersons/annotations/train.json" \
  --output "$LOGXY_DATA_ROOT/forestpersons/manifests/train5000.json" \
  --target-images 5000 \
  --seed 20261012
```

### C. Ultralytics YOLO format conversion (subset or full official split)
```bash
python scripts/prepare_yolo_forestpersons.py \
  --root "$LOGXY_DATA_ROOT/forestpersons" \
  --train-manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/train_full_core.json" \
  --val-manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/calibration_disjoint.json" \
  --val-source-split train \
  --output-dir "$LOGXY_OUTPUT_ROOT/yolo_datasets/forestpersons_full_rgb"
```
*(Use `--val-source-split train` so calibration images come from the disjoint
calibration split carved out of `train`, keeping official `val` and `test`
completely untouched during training.)*

## 4. ForestPersonsIR (Thermal): Historical Subsets & Full Official Dataset

### A. Historical pilot (`400/100/600`), nested scaling (`400/1000/3000`), and locked `test1376`
```bash
# Pilot (train400 seq 060, calibration100 seq 056, val600 seqs 052/073/077)
python scripts/prepare_forestpersons_ir_pilot.py \
  --official-root "$LOGXY_DATA_ROOT/forestpersons_ir/official" \
  --output-root "$LOGXY_DATA_ROOT/forestpersons_ir/pilot_400_100_600_20261110" \
  --workers 8

# Nested train400 / train1000 / train3000
python scripts/prepare_forestpersons_ir_scaling.py \
  --official-root "$LOGXY_DATA_ROOT/forestpersons_ir/official" \
  --pilot-root "$LOGXY_DATA_ROOT/forestpersons_ir/pilot_400_100_600_20261110" \
  --output-root "$LOGXY_DATA_ROOT/forestpersons_ir/scaling_train3000" \
  --workers 8

# Untouched official locked test1376 (seqs 055, 076, 084)
python scripts/prepare_forestpersons_ir_test.py \
  --official-root "$LOGXY_DATA_ROOT/forestpersons_ir/official" \
  --prior-pilot-root "$LOGXY_DATA_ROOT/forestpersons_ir/pilot_400_100_600_20261110" \
  --output-root "$LOGXY_DATA_ROOT/forestpersons_ir/official_test_1376_20261110" \
  --workers 8
```

### B. Full official ForestPersonsIR split-preserving manifests
After mirroring the approved `etri/ForestPersonsIR` dataset under
`$LOGXY_DATA_ROOT/forestpersons_ir/full_official` (preserving official
`annotations/{train,val,test}.json` and `images/`), generate sequence-disjoint
manifests (reserving `056_FPV_Person_summer_forest` for calibration):
```bash
python scripts/prepare_full_dataset_manifests.py \
  --dataset forestpersons_ir \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons_ir/full_official" \
  --calibration-groups 056_FPV_Person_summer_forest \
  --output-dir "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/manifests"
```

### C. Thermal YOLO preparation (subset or full split)
```bash
python scripts/prepare_phase16a6_thermal_yolo.py \
  --training-root "$LOGXY_DATA_ROOT/forestpersons_ir/full_official" \
  --training-manifest "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/manifests/train_full_core.json" \
  --calibration-root "$LOGXY_DATA_ROOT/forestpersons_ir/full_official" \
  --calibration-manifest "$LOGXY_DATA_ROOT/forestpersons_ir/full_official/manifests/calibration_disjoint.json" \
  --output-dir "$LOGXY_OUTPUT_ROOT/yolo_datasets/forestpersons_ir_full_thermal"
```

## 5. Thermal Pseudo-Mask Generation (`DinoUNetInspired`)

Thermal silhouette pseudo-masks are generated deterministically on the fly inside
`src/forestpersons/segmentation/thermal_pseudo_masks.py`
(`build_thermal_box_or_pseudo_mask(..., mode="thermal_pseudo_mask")`):
- Operates **strictly inside** each ground-truth COCO bounding box (zero pixels
  outside GT boxes can ever become positive).
- Computes 1D Otsu thresholding (`otsu_threshold`) with automatic hot-vs-cold
  polarity detection (comparing inner box core vs. 1-pixel border ring).
- Applies a deterministic elliptical fallback whenever the box is `<4px` on
  either side, contrast is `<0.03`, or Otsu fill falls outside `[0.15, 0.95]`.
- Used automatically by `scripts/run_phase16c6_dino_unet_thermal.py` and
  `scripts/train_dino_unet.py --modality thermal --mask-mode thermal_pseudo_mask`
  with zero external mask storage needed (parallelized across CPU workers via
  `DataLoader --num-workers`).

## 6. ForestBelongings (Conservative False-Positive Analysis)

```bash
python scripts/download_forestbelongings_manifest.py \
  --manifest "$LOGXY_DATA_ROOT/forestbelongings/manifests/review_subset.jsonl" \
  --repository-tree "$LOGXY_DATA_ROOT/forestbelongings/repository_tree.json" \
  --output-root "$LOGXY_DATA_ROOT/forestbelongings" \
  --revision 380f4c82be633135bd73dcc477efa928d5738842
```
- **Limitation:** ForestBelongings contains outdoor gear/belongings and may
  contain people. Overlap with a belonging box is **not** automatically a
  confirmed person FP without conservative attribution (`scripts/evaluate_forestbelongings_confusion.py`).

## 7. POP (High-Altitude Thermal Domain Adaptation & Evaluation)

### A. Historical Phase 16A.5 / 16A.5.1 bounded adaptation & replay
```bash
python scripts/prepare_phase16a5_pop.py \
  --archive "$LOGXY_DATA_ROOT/pop_song_2024/POP.zip" \
  --extracted-root "$LOGXY_DATA_ROOT/pop_song_2024/extracted/POP" \
  --output-root "$LOGXY_DATA_ROOT/pop_song_2024/phase16a5_adaptation_20261126_v2"

python scripts/prepare_phase16a5_1_replay.py \
  --source-manifest "$LOGXY_DATA_ROOT/forestpersons_ir/scaling_train3000/manifests/train1000.json" \
  --source-annotations "$LOGXY_DATA_ROOT/forestpersons_ir/scaling_train3000/annotations/train.json" \
  --source-root "$LOGXY_DATA_ROOT/forestpersons_ir/scaling_train3000" \
  --count 100 \
  --output "$LOGXY_DATA_ROOT/pop_song_2024/phase16a5_adaptation_20261126_v2/manifests/ir_source_replay100.json"
```

### B. Full official POP manifests (`F1–F12` train, `F13–F14` cal, `F15–F16` dev, `T1–T3` protected test)
```bash
python scripts/prepare_full_dataset_manifests.py \
  --dataset pop \
  --dataset-root "$LOGXY_DATA_ROOT/pop_song_2024/extracted/POP" \
  --output-dir "$LOGXY_DATA_ROOT/pop_song_2024/manifests/full_official"
```

## 8. AIResQ (Independent Thermal Evaluation Only)

Place `AIResQ_Benchmark.zip` under `$LOGXY_DATA_ROOT/airesq_benchmark/` (from
`https://zenodo.org/records/17405074` — benchmark archive only, **never** the
larger training set):
```bash
export LOGXY_DATA_ROOT="/path/to/data"
python scripts/verify_phase16c2_archive.py
python scripts/audit_phase16c2_airesq.py \
  "$LOGXY_DATA_ROOT/airesq_benchmark/AIResQ_Benchmark.zip" \
  "$LOGXY_OUTPUT_ROOT/phase16c2_airesq/audit"
```
- **Integrity requirements:** Exact size `1,609,176,235` bytes and MD5
  `6a7e8920ee62c6c8234e0f08e631410a`.

## 9. Mandatory Dataset Integrity Checks

Before any training or evaluation, verify file readability, annotation validity,
and zero cross-split leakage:
```bash
python scripts/logxy_validate.py dataset \
  --dataset-root "$LOGXY_DATA_ROOT/forestpersons/images" \
  --manifest "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/train_full_core.json" \
  --disjoint-from "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/calibration_disjoint.json" \
  --disjoint-from "$LOGXY_DATA_ROOT/forestpersons/manifests/full_official/val_official.json" \
  --open-images
```
Abort immediately if `valid` is `false`.
