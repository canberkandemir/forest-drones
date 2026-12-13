from scripts.selection.build import pareto, source_record, table, read, M, LABELS, settings
import pytest


def test_frontier_respects_cost_and_ties():
    rows = [
        dict(id=i, protocol="same", ap=a, fp=f) for i, (a, f) in enumerate([(1, 1), (2, 2), (1, 2), (1, 1)])
    ]
    assert pareto(rows, ["ap"], "fp") == {0, 1, 3}
    rows[0]["protocol"] = "different"
    with pytest.raises(AssertionError):
        pareto(rows, ["ap"], "fp")


def test_motion_denominator():
    row = source_record("30", dict(moving_FP25=0, pooled_AP75=1, pooled_R25=1))
    assert row["FP25"] == 0
    assert row["R25"] == row["AP75"] == row["FP50"] == ""


def test_selection_lineage():
    profiles = table("profiles")
    ids = {p["id"] for p in profiles}
    assert len(ids) == len(profiles) == 30
    links = {LABELS[t] + "#" + i for p in profiles if ":" in p["source"] for t, i in [p["source"].split(":")]}
    audit = read(M / "mr13_final_candidate_matrix.csv")
    assert len(audit) == 18 and all(x["result_id"] in links for x in audit)
    assert all(r["profile"] in ids | {"manual"} for r in table("routes"))


def test_no_global_aos_cutoff():
    cfg = settings("28", {"id": "rescue"}, {"pipeline_id": "F_P2b_f_rescue"})
    assert cfg["threshold"] is None and not cfg["held_scene_thresholds_rounded"]
    assert cfg["probabilities"] == "FP32" and cfg["views"] == 16
