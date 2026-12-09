# LogXY benchmark index

[Phase 16C.1](../reports/phase16c1_paired_statistical_validation_2026-12-09.md) provides paired folder-bootstrap intervals and matched-budget FROC. Full aggregate tables are in `phase16c1/`.

`phase16b_dino_wm_2026-12-08.json` and its CSV companion record the bounded
AOS raw-thermal action-free DINO-WM-inspired feature forecast. Official
scene-disjoint train/validation/test splits and timestamp-verified windows are
used. The learned predictor is compared with persistence and history averaging.
Detection metrics are explicitly unavailable because raw AOS person boxes are
not released; these rows must not be ranked with detector benchmarks.

The benchmark index is an additive reporting layer over the experiment
registry. The registry remains the source of truth for execution status and
artifact paths.

`phase16a17_error_decomposition_2026-12-08.json` and its CSV companion contain
the saved-prediction-only single-class error decomposition for seven compatible
model/protocol pairs. Raw proposal-stage attribution is limited to the
preserved Frozen/LoRA holdout artifacts; all other rows explicitly begin after
top-300/NMS. Oracle rows are diagnostic and non-deployable.

`phase16a16_few_shot_completion_20261208.json` and its CSV companion contain
the protected-partition-clean B400 Frozen/YOLO comparison and the
resource-safety interruption record for LoRA. Calibration200 selects the fixed
operating threshold and val600 is evaluation-only. Historical Phase 13 curves
remain under their original manifests and are referenced rather than merged;
the new protocol is image-isolated but not scene-disjoint. Saved diagnostic
coverage is post-NMS/top-300 only because raw-head candidates were not exported.

- `phase1_experiment_inventory_20261112.csv` contains every registry row and
  preserves the original status, paths, dataset description and metric notes.
- `phase1_verified_results_20261112.csv` contains only results whose metrics
  and evaluation provenance can be represented in normalized columns without
  interpretation.
- `phase1_benchmark_summary_20261112.json` records row counts, status counts,
  supported metrics and source files.

The literal value `unavailable` means the source did not report a metric or the
metric was not applicable. It must not be interpreted as zero.

`phase16a15_scene_disjoint_evaluation_2026-12-07.json` and its CSV companion
record the matched fresh-head train400 comparison between an image-disjoint
diagnostic that shares all 40 released sequence folders with evaluation and a
primary arm with zero released-folder overlap. Calibration100 is group-isolated
from both arms and evaluation200. The released folder is the strongest verified
grouping unit, not a guaranteed physical scene or identity. Both calibration
thresholds exceeded 0.425 FP/image after transfer; this failure is retained.

`phase16a13_feature_representation_ablation_2026-12-04.json` and its CSV
companion record the capacity-matched block 3/6/9/12 and Full-MVR comparison on
ForestPersons RGB and ForestPersonsIR thermal development splits. RGB arms use
train400/20 epochs; thermal arms use matched RGB initialization plus two
adaptation epochs. Thresholds come only from calibration200/calibration100.
Thermal val FP-budget overshoots are retained rather than hidden, and the
unexecuted pairwise/learned-weight arms are not represented as zero-valued rows.

Rebuild the index without model inference or W&B activity:

```bash
PYTHONPATH=src python scripts/build_phase1_benchmark_index.py
```

Records are directly comparable only when dataset, split, image-set identity,
metric family, matching, candidate budget, threshold-selection protocol and
postprocessing provenance are compatible. Cross-dataset and cross-split rows
remain useful evidence but are not ranked together.

Phase 2 additions are kept separate from the frozen Phase 1 normalized table.
`phase2_original_unet_results_20261116.json` records the first thermal
box-supervised original U-Net result. It contains detection metrics only;
genuine segmentation metrics are unavailable because ForestPersonsIR provides
no masks or polygons.

`phase3b_isic2016_original_unet_20261116.json` is a separate genuine medical
segmentation result family. It records dataset-level and mean-per-image
Dice/IoU plus HD95 for the official ISIC 2016 test set. It must not be merged
with ForestPersons box-detection AP or the earlier weak-box thermal U-Net.

`phase3c_isic2016_dino_unet_inspired_20261116.json` records the directly
matched Phase 3C ISIC result. It uses the same manifest, calibration protocol,
official test and metric implementation as Phase 3B, while explicitly marking
the model as an MPS-safe adaptation rather than a faithful official Dino U-Net
reproduction.

`phase4_thermal_dinov3_lora_20261116.json` records the ForestPersonsIR
thermal Full-MVR FCOS comparison among the historical frozen baseline, a
training-budget-matched frozen continuation and q/v LoRA. Checkpoints and
thresholds were selected on calibration100 before val600 was evaluated. The
separate matched-FP entry is explicitly post-hoc diagnostic evidence and is
not an operationally selected validation threshold.

`phase5_thermal_data_scaling_20261117.json` and its CSV companion record the
equal-exposure train400/train1000/train3000 matrix for frozen and q/v LoRA
Full-MVR FCOS. Every arm uses 750 optimizer steps and calibration100-only
threshold selection. The locked test was not accessed. train400→train1000 also
changes sequence diversity; saved-candidate localization is post-top300/NMS.

`phase6_thermal_generalization_20261117.json` and its CSV companion record the
fixed-threshold assessment of the selected train1000 frozen and train3000 LoRA
thermal detectors on sequences055/076/084. No genuinely untouched accessible
sequence remained; these files therefore label the result as a previously
exposed locked final assessment, not a new independent benchmark. Pooled AP is
kept separate from per-sequence AP, and evaluation-derived threshold sweeps
are excluded from the operational table.

`phase7_thermal_confidence_localization_20261117.json` and its CSV companion
record development-only confidence calibration and score re-ranking on
ForestPersonsIR. Sequence056 is chronologically divided into fit50 and tune50;
val600 sequences052/073/077 are diagnostic and have been examined previously.
Locked test sequences055/076/084 were not accessed. Candidate reliability is
reported separately from deployable operating metrics, and val-derived
matched-FP thresholds are explicitly diagnostic rather than selected operating
points.

`phase8_thermal_nms_localization_20261117.json` and its CSV companion record
the fixed hard-NMS, linear/Gaussian Soft-NMS and local-consensus comparisons.
Sequence056 fit50/tune50 and val600 remain development-only; locked sequences
055/076/084 were not accessed. The benchmark separates raw/top-300/post-NMS
coverage from AP and labels GT-IoU ordering as a non-deployable oracle.

`phase8b_thermal_quality_prediction_20261117.json` and its CSV companion record
the candidate-only linear/MLP localization-quality experiment. Predictor fit
uses eligible training sequences, alpha/threshold selection uses sequence056
tune50, and val600 remains exploratory. Frozen candidates are detector-out-of-
sample; LoRA candidates are detector-in-sample. Locked sequences055/076/084
were not accessed.

`phase9_rgb_thermal_existing_results_20261117.json` and its CSV companion
consolidate only previously executed AOS integral and RGBTDronePerson results.
They do not introduce a new cross-dataset ranking: AOS is valid only in its
official virtual integral frame, while the RGBTDronePerson local-window pilot
is explicitly exploratory because a later registration gate failed. Phase 9
performed no model inference or training and therefore created no W&B run.

`phase10_forestbelongings_metadata_20261117/` contains a metadata-only audit,
class-count table and frozen official-validation manifest. The manifest marks
conservatively inferred train acquisition-group overlap and leaves 1,179 of
4,486 validation images primary-eligible. It contains no images, predictions
or detector metrics. Belonging overlaps remain review candidates rather than
confirmed false positives.

`phase10b_forestbelongings_evaluation_20261118.json` records the subsequent
authorized validation acquisition and unchanged YOLO11s/Frozen-MVR/LoRA-MVR
evaluation on the 1,179 primary-eligible images. It reports released-person
matches and conservative belonging-overlap candidates separately, records nine
online W&B run IDs, and explicitly leaves confirmed false positives null. Raw
images, predictions and the local review gallery remain outside Git.

`phase10c_forestbelongings_review_20261119.json` records the review gate rather
than a model benchmark. Sixty held-out candidates are prepared. The user later
reported all 60 as false person detections in one bulk statement, but did not
select a structured belonging/other/ambiguous subtype; this is not represented
as 60 individual visual verifications. The interface can now store a single
confirmed bulk decision with provenance and without overwriting existing
reviews. The local composites, reviews and raw predictions remain outside Git;
held-out cases are blocked from filter fitting and calibration.

`phase10d_forestbelongings_hard_negative_20261119.json` records the independent
development-data gate. It verifies acquisition-group-isolated official-train
partitions, unchanged detector candidate generation, and three unreviewed
local-only packages. It contains no learned-filter metric: the protected Phase
10C labels remain evaluation-only and the new packages have zero human labels,
so fitting, calibration, ForestPersons comparison, and protected evaluation
were intentionally not performed.

`phase10e_forestbelongings_silver_filter_20261119.json` records the exploratory
automatic-label experiment. ForestPersons GT matches supply positives and
person/crowd-excluded ForestBelongings overlaps supply explicitly noisy silver
negatives. Geometry-only logistic/MLP filters are calibrated on independent
groups, evaluated on scene216, and only then applied to the protected
ForestBelongings partition. Proxy overlap suppression and the selectively
reviewed 60-case result are kept separate from verified population FP claims.

`phase11_pose_season_visibility_20261119.json` records the immutable saved-
prediction robustness comparison on RGB holdout1200 and thermal test1376,
including supported visibility, pose and season summaries and explicit
metadata limitations.

`phase12_satellite_vs_web_dinov3_20261119.json` records the bounded matched
frozen ViT-L/16 Full-MVR comparison. It is a controlled web-versus-satellite
pretraining comparison within ViT-L, but not a controlled comparison against
the canonical ViT-S model because no official SAT-493M ViT-S/16 checkpoint is
available. Calibration200 and val600 are image-disjoint but share scene IDs.

`phase13_few_shot_label_efficiency_20261120.json` and its CSV companion record
the bounded single-seed label-efficiency matrix. Frozen Full-MVR covers all
five nested budgets; LoRA covers B100 and YOLO11s covers B100/B1000. Missing
matrix cells are explicitly unexecuted, not zeros. Thresholds come only from
calibration200; actual val600 FP-budget overshoots are retained.

`phase14_alternative_detectors_efficientad_20261120.json` and its CSV companion
record the single-seed train400 RT-DETR-L pilot against the matched Frozen
Full-MVR reference, plus calibration-locked EfficientAD proposalization.
RT-DETR exceeds the val600 FP target after calibration transfer, and the
EfficientAD proposal row must not be confused with its separate patch AUROC/AP.
CUDA-only and license-gated candidates remain descriptive rather than
zero-valued benchmark rows.

`phase15_cross_dataset_generalization_20261121.json` and its CSV companion
separate source-domain context, controlled POP thermal transfer, historical
SARD comparisons and the incompatible AOS integral representation. POP AP is
threshold-independent; strict source and target-calibrated rows differ only in
operating metrics. Missing target visibility labels are null, not zero. NOMAD,
WiSARD and HERIDAL inventory entries are audits rather than executed results.

`phase16a_multiview_temporal_aggregation_20261121.json` and its CSV companion
consolidate historical ForestPersons pseudo-multiview evidence and new
saved-prediction temporal scoring on SARD and POP. POP configuration is fixed
from the independent SARD calibration before POP evaluation. Rows use
frame-level metrics only: no target provides track identity, and blank R20/R40
values are unavailable rather than zero. AOS geometry is inventory evidence,
not an executed raw-view detector comparison.

`phase16a1_forestpersons_multiscale_tta_20261121.json` and its CSV companion
contain the calibration200-locked single-image scale/flip TTA comparison for
Frozen Full-MVR, LoRA Full-MVR and YOLO11s on val600. All augmentation boxes
are restored to original-image coordinates. WBF confidence is averaged rather
than summed. Actual val600 FP rates are preserved even when calibration
transfer exceeds 0.425 FP/image; these rows are not temporal or multi-view.

`phase16a2_thermal_multiscale_tta_20261125.json` and its CSV companion extend
the identical scale/flip matrix to ForestPersonsIR. Calibration100 alone
selects parameters; val600 is development evidence and the sequence-disjoint
test1376 result is explicitly historically examined rather than pristine
unseen evidence. The YOLO11s row is RGB-train5000 zero-shot, not thermal
training. Actual FP-budget failures and all negative configurations are kept.

`phase16a3_nomad_generalization_20261126.json` and its CSV companion record a
blocked acquisition gate, not detector performance. Official annotations and
a fixed actor/location-disjoint bounded protocol were prepared, but the
official Google Drive image quota prevented all selected image downloads.
Unavailable metrics are not zero and no W&B inference run exists.

`phase16a4_hard_negative_mining_20261126.json` and its CSV companion record a
blocked supervision gate, not detector performance. Saved Phase 10D Frozen-MVR
attributions identify candidate regions, but the eligible acquisition-isolated
training partition has zero independently reviewed negatives. Annotation
overlaps remain uncertain, and the 60 Phase 10C confirmed false positives stay
protected evaluation-only evidence. All planned training metrics are null or
`unavailable`, not zero; no W&B run exists.

`phase16a5_domain_adaptation_20261126.json` and its CSV companion record the
bounded ForestPersonsIR→POP train100 frozen-backbone head adaptation and its
matched zero-shot/source-retention evidence. Exact scene-isolated calibration
and development manifests are used. POP test900 is protected from tuning but
historically exposed, visibility metrics are unavailable, and the separate
diagnostic files report saved post-NMS/top-300 coverage rather than raw-head
proposal coverage. The RGB ForestPersons→SARD task remains blocked because no
independent target training partition exists.

`phase16a5_1_mixed_domain_adaptation_20261126.json` and its CSV companion
record the target-exposure- and optimizer-step-matched 1:1 ForestPersonsIR
replay pilot. The benchmark separates target calibration from source
calibration, reports the calibration-selected shared threshold separately, and
retains actual test FP-budget failures. Other replay ratios and regularization
are unexecuted, not negative results.

`phase16a6_thermal_yolo_training_20261126.json` and its CSV companion add the
missing thermal-trained YOLO11s baseline. train400/train1000 are completed
20-epoch final-checkpoint arms; train3000 is preserved as interrupted and is
not benchmarked. Calibration100-only thresholds, actual val/test FP-budget
overshoots, historical DINO protocol differences, and strict POP zero-shot
results are retained rather than normalized away.

`phase16a7_occlusion_aware_augmentation_20261127.json` and its CSV companion
record the matched single-seed train400 Frozen-MVR control, Random Erasing and
mixed original/random/object-aware augmentation comparison. Synthetic mask
coverage is kept separate from true visibility. Calibration200 selects fixed
thresholds; val600 reports actual transfer, including Random Erasing's FP
budget failure. Historical controlled/vegetation experiments are referenced
but not mixed into the matched rows. holdout1200 is explicitly unavailable
because its cleaned caches were not regenerated.

`phase16a8_visibility_aware_training_20261127.json` and its CSV companion
record the matched train400 positive-only visibility-loss and combined
visibility-sampling/loss study. Historical sampling-only train5000 results are
retained as an explicitly unmatched reference.

`phase16a9_scale_aware_training_20261127.json` and its CSV companion record the
bounded POP mixed-replay control, target-only 512/672/832 multi-scale training,
and target-only object-centric crop comparison. POP size bins use maximum GT
side `<32`, `32–64`, and `>=64` pixels. Calibration-only thresholds, actual
test900 FP-budget failures, saved post-NMS candidate coverage, and the
historically examined ForestPersonsIR source-retention check are retained.

`phase16a10_multi_dataset_training_20261130.json` and its CSV companion record
the nested B200 target-only and balanced ForestPersonsIR/POP replay comparison.
Target exposure and optimizer steps are matched, while total exposure is
explicitly larger for mixed replay. Domain-specific and shared calibration,
actual protected-evaluation FP-budget failures, source retention, visibility,
size-specific saved post-NMS coverage and paired recovered/lost detections are
retained. Raw/pre-NMS coverage and POP visibility are unavailable rather than
fabricated. B400, fresh-head, alternative-ratio, LoRA and third-dataset arms are
listed as unexecuted or blocked.

`phase16a11_thermal_preprocessing_2026-12-02.json` and its CSV companion record
the calibration-only six-method thermal preprocessing screen, the frozen
Gaussian inference evaluation, and the matched one-epoch train400 identity
versus Gaussian continuation. ForestPersonsIR and POP remain separate domains;
POP visibility is unavailable. The files distinguish fixed from recalibrated
thresholds, retain actual FP-budget transfer failures, and report only saved
post-NMS candidate coverage. Raw/pre-NMS coverage was not regenerated.

`phase16a12_environmental_robustness_2026-12-03.json` and its CSV companion
record the bounded clean plus representative-severity corruption matrix for
RGB and thermal YOLO11s/Frozen Full-MVR detectors. Primary rows retain the
clean-domain threshold; secondary rows use independently corrupted calibration
splits and preserve actual val600 FP-budget transfer failures. The six-family
mean excludes clean and RGB-only haze so RGB/thermal means use identical
families. Raw candidate coverage is available for DINOv3 only; YOLO raw values
are blank rather than inferred. Synthetic corruptions are not physical sensor,
motion or atmospheric models. LoRA, additional severities and protected-test
matrices are explicitly unexecuted.

`phase16a14_uncertainty_estimation_2026-12-07.json` and its CSV companion
record the saved-prediction confidence, TTA-disagreement and Frozen–LoRA
uncertainty study, including calibration-locked FP filtering and error-ranking
metrics. Protected holdout/test splits were not accessed.
