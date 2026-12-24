"""Offline CPU-safe regression tests for Stage 11.12A (DINOvTree-Assisted MV Fusion)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from forestpersons.evaluation import EvaluationGroundTruth, EvaluationPrediction
from forestpersons.stage11_12a_dinovtree_fusion import (
    POS_SCENES,
    assert_stage11_12a_split_allowed,
    evaluate_40vp_dual_loso,
    fuse_confidence_refinement_frame,
)

S1112A = ROOT / "docs/publication/stage_11_12a"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_split_guard_blocks_protected_but_allows_f8_f10() -> None:
    for ok_split, ok_scene in [
        ("TRAIN", "O1"),
        ("VALID", "O6"),
        ("TRAIN", "F8"),
        ("TRAIN", "F10"),
        ("non-test AOS", "O3"),
    ]:
        assert_stage11_12a_split_allowed(ok_split, ok_scene)

    for bad_split, bad_scene in [
        ("TEST", "O1"),
        ("TRAIN", "F0"),
        ("TRAIN", "F1"),
        ("TRAIN", "F7"),
        ("TRAIN", "F9"),
        ("TRAIN", "F11"),
        ("ForestPersonsIR test1376", None),
        ("POP protected_test900.json", None),
        ("AIResQ_Benchmark.zip", None),
        ("ForestPersons test.json", None),
    ]:
        with pytest.raises(PermissionError):
            assert_stage11_12a_split_allowed(bad_split, bad_scene)


def test_confidence_refinement_preserves_unmatched_high_conf_thermal() -> None:
    th = [
        {"box": [10.0, 10.0, 30.0, 30.0], "confidence": 0.996},  # unmatched high-conf thermal
        {"box": [100.0, 100.0, 120.0, 120.0], "confidence": 0.950},  # unmatched borderline thermal
        {"box": [200.0, 200.0, 220.0, 220.0], "confidence": 0.920},  # matched by RGB
    ]
    rgb = [{"box": [202.0, 199.0, 222.0, 219.0], "confidence": 0.80}]

    # I1: unmatched thermal 100% preserved, matched boosted
    out_i1 = fuse_confidence_refinement_frame(th, rgb, mode="I1_pos_confirm_boost", alpha=0.25)
    by_src_i1 = {d["source"]: d for d in out_i1}
    assert by_src_i1["both_confirmed"]["confidence"] > 0.920
    pres_scores = sorted(d["confidence"] for d in out_i1 if d["source"] == "thermal_preserved")
    assert pres_scores == [0.950, 0.996]

    # I2: high-conf thermal (>= protect_thr) untouched; low-conf unmatched damped mildly
    out_i2 = fuse_confidence_refinement_frame(
        th, rgb, mode="I2_cond_clutter_suppress", alpha=0.20, beta=0.10, protect_thr=0.985
    )
    prot = [d for d in out_i2 if d["source"] == "thermal_protected"]
    damp = [d for d in out_i2 if d["source"] == "thermal_cond_damped"]
    assert len(prot) == 1 and abs(prot[0]["confidence"] - 0.996) < 1e-9
    assert len(damp) == 1 and abs(damp[0]["confidence"] - 0.950 * 0.90) < 1e-9

    # I3: continuous probability-map ROI mode protects high-conf thermal without hard boxes
    pmap = np.zeros((256, 320), dtype=np.float32)
    pmap[100:115, 125:140] = 0.75  # overlaps [200..220, 200..220] in 512x512
    out_i3 = fuse_confidence_refinement_frame(
        th, [], mode="I3_rgb_probmap_clutter_aware",
        alpha=0.20, beta=0.10, protect_thr=0.985, rgb_prob_map=pmap, source_size=(512, 512),
    )
    src_map = {round(float(d["box"][0]), 1): d for d in out_i3}
    assert abs(src_map[10.0]["confidence"] - 0.996) < 1e-9
    assert src_map[100.0]["confidence"] < 0.950
    assert src_map[200.0]["confidence"] > 0.920


def test_dual_micro_macro_loso_accounting() -> None:
    vp_list = []
    preds = {}
    # Create asymmetric GT counts across O1..O6 to verify micro != macro clearly
    for idx, sc in enumerate(POS_SCENES):
        n_gt = 1 if idx == 0 else 4
        vid = f"VP_{sc}"
        gts = [EvaluationGroundTruth(vid, g + 1, [10 + 30 * g, 10, 30 + 30 * g, 30]) for g in range(n_gt)]
        vp_list.append({"vp_id": vid, "scene": sc, "is_empty": False, "gts": gts})
        # Miss the sole GT in O1, hit all 4 GTs in O2..O6
        if idx == 0:
            preds[vid] = []
        else:
            preds[vid] = [EvaluationPrediction(vid, list(gt.box), 0.99) for gt in gts]
    # Add 1 empty scene
    vp_list.append({"vp_id": "VP_F8", "scene": "F8", "is_empty": True, "gts": []})
    preds["VP_F8"] = []

    res = evaluate_40vp_dual_loso(vp_list, preds, fp_budget=0.425)
    assert abs(res["LOSO_R25_micro"] - (20.0 / 21.0)) < 1e-4
    assert abs(res["LOSO_R25_macro"] - (5.0 / 6.0)) < 1e-4
    assert res["LOSO_R25_micro"] > res["LOSO_R25_macro"]
    assert res["empty_FP"] == 0.0


def test_stage_11_12a_artifacts_hygiene_and_preservation() -> None:
    summary_path = S1112A / "stage_11_12a_summary.json"
    if not summary_path.is_file():
        pytest.skip("Stage 11.12A outputs not generated yet")

    for p in list(S1112A.glob("*.csv")) + list(S1112A.glob("*.json")):
        raw = p.read_bytes()
        assert b"\r\n" not in raw, p.name
        assert "/Users/" not in raw.decode("utf-8"), p.name
    for forbidden in ("*.png", "*.xlsx", "*.pt", "*.pth", "*.npz"):
        assert not list(S1112A.glob(forbidden)), forbidden

    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["stage"] == "11.12A"
    assert s["frozen_winner_changed"] is False
    assert s["protected_test_accessed"] is False
    assert s["airesq_zip_reopened"] is False
    assert s["stage_11_13_started"] is False
    assert len(s["preserved_workbooks_sha256"]) == 10
    assert s["bibliography_counts"] == {"internship": 225, "publication": 237}
    assert s["workbook_out_sheets"] == 94

    # Verify exact baseline reproduction (both micro a64 and macro ref)
    cm = s["canonical_mr25_verified"]
    assert abs(cm["FROC25_0425"] - 0.9948) < 1e-3
    assert abs(cm["LOSO_R25_micro_a64"] - 0.9844) < 1e-3
    assert abs(cm["LOSO_R25_macro_ref"] - 0.9750) < 1e-3
    assert abs(cm["LOSO_FP25"] - 0.3333) < 1e-3
    assert cm["empty_FP"] == 0.0

    main_rows = _read_csv(S1112A / "main_systems_A_to_I.csv")
    by_id = {r["system_id"]: r for r in main_rows}
    for req in (
        "A_thermal_only_mr25",
        "B_lora_fcos_p2b_rescue",
        "C_frozen_fcos_p2b_rescue",
        "D_vitb_web_p2b_rescue_matched",
        "E_dinovtree_p2b_rescue_matched",
        "F_dinovtree_p2b_rescue_devtuned",
        "G_dinovtree_p2b_wbf_matched",
        "H_dinovtree_pre_mv_loc_refine",
        "H_rev_dinovtree_p2b_loc_refine",
        "I1_dinovtree_pos_confirm_p2b",
        "I2_dinovtree_cond_suppress_p2b",
        "I3_dinovtree_probmap_p2b",
        "CTRL_strict_and_agree_dinovtree",
    ):
        assert req in by_id, req

    # Unpaired RGB eval200 table explicitly flagged as unpaired
    aux = _read_csv(S1112A / "rgb_eval200_aux_diagnostics.csv")
    assert all(r["multimodal_pairing"] == "UNPAIRED_AUXILIARY_ONLY" for r in aux)

    # Report exists and contains zero /Users/ paths
    rep = ROOT / "docs/publication/stage_11_12a_dinovtree_multiview_fusion_report.md"
    assert rep.is_file()
    assert "/Users/" not in rep.read_text(encoding="utf-8")
