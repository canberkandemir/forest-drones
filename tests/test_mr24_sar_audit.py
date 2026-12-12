"""Focused unit tests for MR-24 Historical SAR Re-evaluation & Localization Error Audit."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.mr24_sar_audit import (
    assert_mr24_split_allowed,
    audit_prediction_file,
    decompose_localization_errors,
    evaluate_mr24_run,
    paired_sar_bootstrap,
    select_calibration_threshold_at_iou,
    verify_historical_reproduction,
)


def test_mr24_protected_test_split_guard() -> None:
    for blocked in (
        "/data/forestpersons_ir/test1376/test_predictions_coco.json",
        "outputs/phase16a5/pop_mixed/test_predictions_coco.json",
        "outputs/pop/protected_test900/preds.json",
        "outputs/phase16c2_airesq/frozen_predictions.json",
        "data/annotations/test.json",
        "SARAOS_thermal/AOS/TEST/F0.png",
    ):
        try:
            assert_mr24_split_allowed(blocked)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected protected TEST path to be blocked: {blocked}")

    for allowed in (
        "outputs/fusion/yolo_dino_selective_independent1200_20261015/yolo/coco_results.json",
        "outputs/forestpersons_ir/phase5_thermal_scaling_20261116/evaluation_train1000_frozen_cal100_val600/val_predictions_coco.json",
        "outputs/phase16c5_thermal_sahi_pop/thermal_mixed_1to1_full_frame_dev200_predictions.json",
    ):
        assert_mr24_split_allowed(allowed)


def test_mr24_iou25_matching_fp_accounting_and_error_decomposition() -> None:
    # Image 1:
    #   GT0 = [0, 0, 100, 100] (vis=20, non-small)
    #   GT1 = [200, 200, 220, 220] (vis=40, small 400 px^2)
    # Predictions on Image 1:
    #   P0: [0, 0, 100, 100] conf=0.95 -> IoU=1.0 with GT0 (strict TP@75/50/25)
    #   P1: [0, 0, 98, 98]   conf=0.90 -> duplicate of GT0 (FP at all IoUs!)
    #   P2: [200, 200, 232, 232] conf=0.80 -> IoU=(20*20)/(32*32)=0.3906 with GT1 (approx TP@25, FP@50! oversized 2.56x)
    #   P3: [400, 400, 430, 430] conf=0.70 -> pure background FP
    #   P4: [200, 200, 220, 220] conf=0.20 -> below locked thr 0.50 (saved candidate at IoU=1.0 missed at op!)
    gts = [
        EvaluationGroundTruth(annotation_id=1, image_id=1, box=(0.0, 0.0, 100.0, 100.0), visibility_level=20),
        EvaluationGroundTruth(annotation_id=2, image_id=1, box=(200.0, 200.0, 220.0, 220.0), visibility_level=40),
        EvaluationGroundTruth(annotation_id=3, image_id=2, box=(10.0, 10.0, 50.0, 50.0), visibility_level=20),  # completely missed
    ]
    preds = [
        EvaluationPrediction(image_id=1, box=(0.0, 0.0, 100.0, 100.0), confidence=0.95),
        EvaluationPrediction(image_id=1, box=(0.0, 0.0, 98.0, 98.0), confidence=0.90),
        EvaluationPrediction(image_id=1, box=(200.0, 200.0, 232.0, 232.0), confidence=0.80),
        EvaluationPrediction(image_id=1, box=(400.0, 400.0, 430.0, 430.0), confidence=0.70),
        EvaluationPrediction(image_id=1, box=(200.0, 200.0, 220.0, 220.0), confidence=0.20),
    ]
    img_ids = [1, 2]

    decomp = decompose_localization_errors(gts, preds, img_ids, confidence_threshold=0.50)
    go = decomp["gt_outcomes"]
    assert go["op_unique_tp_iou50"] == 1
    assert go["op_unique_tp_iou25"] == 2
    assert go["recovered_unique_persons_iou50_to_iou25"] == 1
    assert go["op_tp_iou75"] == 1
    assert go["op_approx_iou25_50"] == 1
    assert go["op_missed_lt10"] == 1
    assert go["saved_cand_iou50_missed_at_op"] == 1  # GT1 had P4 at conf=0.20
    assert go["no_saved_cand_iou25"] == 1  # Image 2 GT missed completely
    assert decomp["recovered_by_visibility"] == {"40": 1}
    assert decomp["recovered_small_gt"] == 1
    assert decomp["approx_iou25_50_geometry"]["oversized_gt_1_5x"] == 1
    # FP accounting strictly independent per IoU
    assert decomp["fp_taxonomy_iou50"]["tp_iou50"] == 1
    assert decomp["fp_taxonomy_iou50"]["duplicate_iou50"] == 1
    assert decomp["fp_taxonomy_iou50"]["approx_loc_025_050"] == 1
    assert decomp["fp_taxonomy_iou50"]["background_lt_010"] == 1
    assert decomp["fp_taxonomy_iou25"]["tp_iou25"] == 2
    assert decomp["fp_taxonomy_iou25"]["duplicate_iou25"] == 1
    assert decomp["fp_taxonomy_iou25"]["background_lt_010"] == 1


def test_mr24_truncation_detection_repro_check_and_bootstrap() -> None:
    gts = [
        EvaluationGroundTruth(annotation_id=1, image_id=1, box=(0.0, 0.0, 50.0, 50.0), visibility_level=20),
        EvaluationGroundTruth(annotation_id=2, image_id=2, box=(0.0, 0.0, 50.0, 50.0), visibility_level=40),
        EvaluationGroundTruth(annotation_id=3, image_id=3, box=(0.0, 0.0, 50.0, 50.0), visibility_level=70),
        EvaluationGroundTruth(annotation_id=4, image_id=4, box=(0.0, 0.0, 50.0, 50.0), visibility_level=100),
    ]
    # Threshold-filtered file: only scores >= 0.90 present, locked_threshold = 0.90
    trunc_preds = [
        EvaluationPrediction(image_id=1, box=(0.0, 0.0, 50.0, 50.0), confidence=0.95),
        EvaluationPrediction(image_id=2, box=(0.0, 0.0, 75.0, 75.0), confidence=0.92),  # IoU=0.444
    ]
    # Complete ranked file: scores down to 0.05
    ranked_preds = trunc_preds + [
        EvaluationPrediction(image_id=3, box=(0.0, 0.0, 50.0, 50.0), confidence=0.40),
        EvaluationPrediction(image_id=4, box=(100.0, 100.0, 140.0, 140.0), confidence=0.05),
    ]
    img_ids = [1, 2, 3, 4]
    group_of = {1: "g1", 2: "g1", 3: "g2", 4: "g2"}

    with tempfile.TemporaryDirectory() as td:
        p_trunc = Path(td) / "val_trunc_preds.json"
        p_rank = Path(td) / "val_ranked_preds.json"
        p_trunc.write_text(json.dumps([{"image_id": p.image_id, "bbox": [0, 0, 50, 50], "score": p.confidence} for p in trunc_preds]))
        p_rank.write_text(json.dumps([{"image_id": p.image_id, "bbox": [0, 0, 50, 50], "score": p.confidence} for p in ranked_preds]))

        aud_t = audit_prediction_file(p_trunc, trunc_preds, img_ids, locked_threshold=0.90, provenance_stage="post_component_ranked")
        assert not aud_t["ranked_metrics_valid"]
        assert aud_t["truncation_status"] == "threshold_filtered_truncated"

        aud_r = audit_prediction_file(p_rank, ranked_preds, img_ids, locked_threshold=0.90, provenance_stage="post_nms_ranked")
        assert aud_r["ranked_metrics_valid"]

        res_t = evaluate_mr24_run(
            run_id="t1", family="test", model_name="trunc_model",
            ground_truth=gts, predictions=trunc_preds, image_ids=img_ids,
            locked_threshold=0.90, pred_path=p_trunc, provenance_stage="threshold_filtered",
            group_of=group_of,
        )
        assert res_t["ranked"]["AP25"] is None
        assert res_t["operating_point_by_iou"]["iou25"]["recall"] == 0.5
        assert res_t["operating_point_by_iou"]["iou50"]["recall"] == 0.25

        # Calibration selection at IoU25 picks lower threshold than IoU50 when IoU=0.444 box is TP@25
        sel25 = select_calibration_threshold_at_iou(gts, ranked_preds, img_ids, iou_threshold=0.25, fp_budget=0.0)
        sel50 = select_calibration_threshold_at_iou(gts, ranked_preds, img_ids, iou_threshold=0.50, fp_budget=0.0)
        assert sel25["cal_recall"] > sel50["cal_recall"]

        # Reproduction verifier
        ok = verify_historical_reproduction({"AP50": 0.8133, "AP75": 0.2741}, {"AP50": 0.81329, "AP75": 0.27406})
        bad = verify_historical_reproduction({"AP50": 0.8133}, {"AP50": 0.8500})
        assert ok["passed"] and not bad["passed"]

        # Paired SAR bootstrap + exact vectorized weighted_ap parity check
        import numpy as np
        from forestpersons.evaluation import DEFAULT_RECALL_THRESHOLDS
        from forestpersons.mr24_sar_audit import _weighted_ap_batch_exact
        from forestpersons.statistical_validation import match_ranked_outcomes, paired_folder_samples, weighted_ap

        gt_by_img = {g.image_id: [g] for g in gts}
        pred_by_img = {i: [p for p in ranked_preds if p.image_id == i] for i in img_ids}
        fmap = {1: 0, 2: 0, 3: 1, 4: 1}
        outs25 = match_ranked_outcomes(gt_by_img, pred_by_img, img_ids, fmap, 0.25)
        smat = paired_folder_samples(2, 25, 42)
        gt_by_g = np.array([2, 2], dtype=int)
        fast = _weighted_ap_batch_exact(outs25, smat, gt_by_g, np.asarray(DEFAULT_RECALL_THRESHOLDS))
        slow = np.array([weighted_ap(outs25, smat[j], gt_by_g)[0] for j in range(25)])
        assert float(np.max(np.abs(fast - slow))) < 1e-12

        boot = paired_sar_bootstrap(
            models_preds={"m_high": ranked_preds, "m_low": trunc_preds},
            ground_truth=gts, image_ids=img_ids, group_of=group_of,
            pairs=[("m_high", "m_low")], resamples=50, seed=123,
        )
        assert boot["n_groups"] == 2
        assert any(r["metric"] == "AP25" and r["diff_pp"] > 0 for r in boot["pairwise"])
