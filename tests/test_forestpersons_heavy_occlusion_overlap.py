from scripts.analyze_forestpersons_heavy_occlusion_overlap import (
    failure_stage,
    overlap_label,
    summarize,
)


def test_failure_stage_boundaries() -> None:
    assert failure_stage(True, 0.0) == "detected"
    assert failure_stage(False, 0.50) == "iou50_candidate_not_operating_tp"
    assert failure_stage(False, 0.499) == "saved_candidate_localization_below_iou50"
    assert failure_stage(False, 0.10) == "saved_candidate_localization_below_iou50"
    assert failure_stage(False, 0.099) == "no_meaningful_saved_candidate_overlap"


def test_overlap_and_oracle_union_summary() -> None:
    patterns = [(True, True), (True, False), (False, True), (False, False)]
    rows = []
    for index, (yolo, dino) in enumerate(patterns):
        rows.append({
            "visibility": 20,
            "yolo11s_detected": yolo,
            "frozen_mvr_detected": dino,
            "overlap": overlap_label(yolo, dino),
            "yolo11s_failure_stage": failure_stage(yolo, 0.2),
            "frozen_mvr_failure_stage": failure_stage(dino, 0.6),
        })
    result = summarize(rows)["20"]
    assert result["both"] == result["yolo_only"] == result["dino_only"] == result["neither"] == 1
    assert result["yolo_recall"] == 0.5
    assert result["frozen_mvr_recall"] == 0.5
    assert result["oracle_union_recall"] == 0.75
