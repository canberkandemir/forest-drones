from __future__ import annotations

import math

import pytest

from forestpersons.evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    SAR_FP_BUDGETS,
    evaluate_froc_at_iou,
    evaluate_sar_detection_suite,
)


def test_sar_suite_separates_ap25_from_coco_ap_and_independent_matching() -> None:
    """Predictions with 0.25 <= IoU < 0.50 count as TP at IoU25 and FP at IoU50/75."""

    # Image 1: GT box [0, 0, 10, 10] (area=100, center=(5,5), diag=sqrt(200))
    # Pred A: [0, 0, 10, 10] -> IoU=1.0 (TP at 25/50/75)
    # Image 2: GT box [0, 0, 10, 10]
    # Pred B: [5, 0, 15, 10] -> inter=50, union=150, IoU=1/3=0.3333 (TP at 25, FP at 50/75)
    # Pred C (empty Image 3): [20, 20, 30, 30] -> FP at 25/50/75
    # Image 4: empty
    image_ids = [1, 2, 3, 4]
    gts = [
        EvaluationGroundTruth(image_id=1, annotation_id=1, box=[0.0, 0.0, 10.0, 10.0]),
        EvaluationGroundTruth(image_id=2, annotation_id=2, box=[0.0, 0.0, 10.0, 10.0]),
    ]
    preds = [
        EvaluationPrediction(image_id=1, box=[0.0, 0.0, 10.0, 10.0], confidence=0.95),
        EvaluationPrediction(image_id=2, box=[5.0, 0.0, 15.0, 10.0], confidence=0.80),
        EvaluationPrediction(image_id=3, box=[20.0, 20.0, 30.0, 30.0], confidence=0.60),
    ]

    suite = evaluate_sar_detection_suite(gts, preds, image_ids, confidence_threshold=0.50)

    # Standard COCO AP averages 0.50:0.95 ONLY (not AP25)
    assert suite["ap_by_iou"]["AP25"] == pytest.approx(1.0, abs=1e-6)
    assert suite["ap_by_iou"]["AP50"] == pytest.approx(0.5, abs=1e-2)
    assert suite["ap_by_iou"]["AP75"] == pytest.approx(0.5, abs=1e-2)
    assert suite["coco_standard"]["AP"] == pytest.approx(0.5, abs=1e-2)
    assert suite["coco_standard"]["AP"] < suite["ap_by_iou"]["AP25"]

    # Independent one-to-one matching and separate FP accounting per IoU threshold
    op25 = suite["operating_by_iou"]["iou25"]
    op50 = suite["operating_by_iou"]["iou50"]
    op75 = suite["operating_by_iou"]["iou75"]

    assert op25["tp"] == 2 and op25["fp"] == 1 and op25["fp_per_image"] == pytest.approx(0.25)
    assert op25["recall"] == pytest.approx(1.0)
    assert op50["tp"] == 1 and op50["fp"] == 2 and op50["fp_per_image"] == pytest.approx(0.50)
    assert op50["recall"] == pytest.approx(0.5)
    assert op75["tp"] == 1 and op75["fp"] == 2 and op75["fp_per_image"] == pytest.approx(0.50)

    # Center localization error and pred/GT area ratio
    # At IoU25: pred A has center err 0, pred B has center err 5.0 -> mean 2.5, median 2.5; area ratio both 1.0
    assert op25["center_error_px_mean"] == pytest.approx(2.5, abs=1e-6)
    assert op25["center_error_px_median"] == pytest.approx(2.5, abs=1e-6)
    assert op25["pred_to_gt_area_ratio_median"] == pytest.approx(1.0, abs=1e-6)
    # At IoU50: only pred A matches -> center err 0.0
    assert op50["center_error_px_mean"] == pytest.approx(0.0, abs=1e-6)


def test_sar_froc_fp_budgets_and_area_ratio_geometry() -> None:
    """Verify exact FROC recall at 0.15, 0.25, 0.30, 0.35, 0.425 FP/image and area ratio."""

    # 10 images (so 1 FP = 0.10 FP/img, 2 FP = 0.20, 3 FP = 0.30, 4 FP = 0.40)
    image_ids = list(range(1, 11))
    gts = [
        EvaluationGroundTruth(image_id=1, annotation_id=1, box=[0.0, 0.0, 10.0, 10.0]),  # area 100
        EvaluationGroundTruth(image_id=2, annotation_id=2, box=[0.0, 0.0, 10.0, 10.0]),  # area 100
        EvaluationGroundTruth(image_id=3, annotation_id=3, box=[0.0, 0.0, 10.0, 10.0]),  # area 100
        EvaluationGroundTruth(image_id=4, annotation_id=4, box=[0.0, 0.0, 10.0, 10.0]),  # area 100
    ]
    # Ranked predictions:
    # 0.99: TP on img 1 (exact match, area ratio 1.0) -> FP/img = 0.0, R = 0.25
    # 0.90: FP on img 5 -> FP/img = 0.10
    # 0.85: TP on img 2 (2x area box [0,0,14.142,14.142], IoU=0.50) -> FP/img = 0.10, R = 0.50
    # 0.80: FP on img 6 -> FP/img = 0.20
    # 0.75: FP on img 7 -> FP/img = 0.30
    # 0.70: TP on img 3 -> FP/img = 0.30, R = 0.75
    # 0.65: FP on img 8 -> FP/img = 0.40
    # 0.60: TP on img 4 -> FP/img = 0.40, R = 1.00
    s = math.sqrt(200.0)
    preds = [
        EvaluationPrediction(image_id=1, box=[0.0, 0.0, 10.0, 10.0], confidence=0.99),
        EvaluationPrediction(image_id=5, box=[0.0, 0.0, 5.0, 5.0], confidence=0.90),
        EvaluationPrediction(image_id=2, box=[0.0, 0.0, s, s], confidence=0.85),
        EvaluationPrediction(image_id=6, box=[0.0, 0.0, 5.0, 5.0], confidence=0.80),
        EvaluationPrediction(image_id=7, box=[0.0, 0.0, 5.0, 5.0], confidence=0.75),
        EvaluationPrediction(image_id=3, box=[0.0, 0.0, 10.0, 10.0], confidence=0.70),
        EvaluationPrediction(image_id=8, box=[0.0, 0.0, 5.0, 5.0], confidence=0.65),
        EvaluationPrediction(image_id=4, box=[0.0, 0.0, 10.0, 10.0], confidence=0.60),
    ]

    froc50 = evaluate_froc_at_iou(gts, preds, image_ids, iou_threshold=0.50, fp_budgets=SAR_FP_BUDGETS)
    r = froc50["recall_at_fp_budgets"]
    assert r["0.15"] == pytest.approx(0.50)
    assert r["0.25"] == pytest.approx(0.50)
    assert r["0.3"] == pytest.approx(0.75)
    assert r["0.35"] == pytest.approx(0.75)
    assert r["0.425"] == pytest.approx(1.00)

    suite = evaluate_sar_detection_suite(gts, preds, image_ids, confidence_threshold=0.84)
    op50 = suite["operating_by_iou"]["iou50"]
    # Img 1 ratio = 1.0, Img 2 ratio = 2.0 -> mean 1.5
    assert op50["pred_to_gt_area_ratio_mean"] == pytest.approx(1.5, abs=1e-4)
