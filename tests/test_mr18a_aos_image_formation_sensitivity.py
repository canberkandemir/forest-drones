"""Unit tests for MR-18 Stage 18A AOS optical/geometric sensitivity analysis."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import run_mr18a_aos_image_formation_sensitivity as mr18a  # noqa: E402


def test_parse_aos_filename_extracts_all_five_parameters() -> None:
    m1 = mr18a.parse_aos_filename("TS20200108F1_rot000_fpH-0.25_rx-2.0_ry2.0_conAHE.png")
    assert m1["site_code"] == "TS20200108F1"
    assert m1["rot_deg"] == 0
    assert m1["fpH_m"] == pytest.approx(-0.25)
    assert m1["rx_deg"] == pytest.approx(-2.0)
    assert m1["ry_deg"] == pytest.approx(2.0)
    assert m1["conAHE"] is True
    assert m1["tilt_group"] == "2_dual_axis_4deg"
    assert m1["defocus_group"] == "3_extreme_3params"
    assert m1["is_rot000"] is True
    assert m1["is_canonical_optics"] is False

    m2 = mr18a.parse_aos_filename("KW20200410S2empty_rot188_fpH0.00_rx0.0_ry0.0.png")
    assert m2["rot_deg"] == 188
    assert m2["fpH_m"] == pytest.approx(0.0)
    assert m2["conAHE"] is False
    assert m2["is_rot000"] is False
    assert m2["is_canonical_optics"] is True
    assert m2["rot_quadrant"] == "Q3_181_270"

    with pytest.raises(ValueError):
        mr18a.parse_aos_filename("bad_name.png")


def test_build_train_valid_manifest_excludes_test_split(tmp_path: Path) -> None:
    for split, scene in (("TRAIN", "O1"), ("VALID", "O6"), ("TEST", "F0")):
        d = tmp_path / split / scene
        d.mkdir(parents=True)
        for name in (
            "SITE_rot000_fpH0.00_rx0.0_ry0.0.png",
            "SITE_rot000_fpH0.25_rx0.0_ry0.0_conAHE.png",
            "SITE_rot090_fpH0.00_rx0.0_ry0.0.png",
            "SITE_rot090_fpH0.25_rx2.0_ry2.0.png",  # neither Slice A nor Slice B
        ):
            (d / name).write_bytes(b"png")
            (d / name).with_suffix(".txt").write_text("0 0.5 0.5 0.1 0.1\n", encoding="utf-8")

    records, gt_map, inv = mr18a.build_train_valid_manifest(tmp_path)
    assert inv["test_split_accessed"] is False
    assert {r["split"] for r in records} == {"TRAIN", "VALID"}
    assert len(records) == 6  # 3 per scene x 2 scenes
    assert inv["slice_a_images"] == 4
    assert inv["slice_b_images"] == 4
    assert len(gt_map) == 6


def test_dino_unet_component_area_suppression_audit() -> None:
    # 100x100 probability map with a small 5x5=25px TP blob (suppressed by min_area=64)
    # and a larger 10x10=100px TP blob (kept by min_area=64)
    prob = np.zeros((100, 100), dtype=np.float32)
    prob[10:15, 10:15] = 0.995  # area=25 -> [10, 10, 15, 15]
    prob[50:60, 50:60] = 0.995  # area=100 -> [50, 50, 60, 60]
    gt_map = {
        "img1": [
            EvaluationGroundTruth("img1", "1", [10.0, 10.0, 15.0, 15.0]),
            EvaluationGroundTruth("img1", "2", [50.0, 50.0, 60.0, 60.0]),
        ]
    }
    audit = mr18a.analyze_dino_unet_component_areas(
        [{"image_id": "img1", "source_size": (100, 100), "prob": prob}],
        gt_map,
        {"img1"},
        mask_threshold=0.30,
        score_aggregation="p90",
        score_threshold=0.99,
    )
    assert audit["suppressed_tp_count_at_min_area_64"] == 1
    assert audit["tp_component_area_above_locked_score"]["count"] == 2
    assert audit["tp_component_area_above_locked_score"]["lt_64_count"] == 1


def test_size_bucket_recall_and_cli_help() -> None:
    gt_map = {
        "img1": [
            EvaluationGroundTruth("img1", "s", [0.0, 0.0, 20.0, 20.0]),  # area=400 (small)
            EvaluationGroundTruth("img1", "m", [50.0, 50.0, 100.0, 100.0]),  # area=2500 (medium)
        ]
    }
    preds = {"img1": [EvaluationPrediction("img1", [50.0, 50.0, 100.0, 100.0], 0.90)]}
    res = mr18a.evaluate_size_bucket_recall(gt_map, preds, ["img1"], 0.50, median_area_512=1000.0)
    assert res["coco_small_lt1024"]["recall_iou50"] == pytest.approx(0.0)
    assert res["coco_medium_1024_9216"]["recall_iou50"] == pytest.approx(1.0)

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts/run_mr18a_aos_image_formation_sensitivity.py"), "--help"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--aos-thermal-root" in proc.stdout
    assert "--yolo-python" in proc.stdout
    assert "--wandb-mode" in proc.stdout
