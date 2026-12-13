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


def test_export_integrity():
    import json
    from pathlib import Path
    from scripts.selection.build import B, sha

    base = B / "final_selection_20261213"

    def rows(name):
        return read(base / ("final_" + name + ".csv"))

    check = {r["key"]: r for r in rows("checkpoint_manifest")}
    assert len(check) == 11
    decisions = {r["id"]: r for r in rows("model_selection")}
    assert len(decisions) == 30 and len(rows("candidate_selection_audit")) == 18
    for row in rows("reproducibility_manifest"):
        cfg = json.loads(Path(row["config"]).read_text())
        assert not cfg["field_validated"] and cfg["fp_budget"] == 0.425
        for model in cfg["checkpoints"]:
            assert check[model["key"]]["sha256"] == model["sha256"]
            file, func = model["inference_entry"].split(":")
            assert "def " + func + "(" in Path(file).read_text()
        assert cfg["source"] == decisions[row["id"]]["result_id"] == row["result"]
        if row["result"] != "legacy":
            assert sha(Path(row["source"])) == row["sha256"]
    assert float(decisions["localize"]["margin"]) < 0 and decisions["localize"]["status"] == "conditional"
    assert float(decisions["weighted"]["margin"]) < float(decisions["rescue"]["margin"])


def test_fusion_order_parameters():
    import json
    from pathlib import Path

    def params(name):
        return json.loads(Path(f"configs/final_selection/{name}.json").read_text())["settings"]

    assert params("localize")["loc_w_th"] == 0.60
    assert params("sync_localize")["loc_w_th"] == 0.55
    assert params("sync_localize")["confidence"] == "preserve thermal"
    assert params("tiles")["rgb_merge_iou"] == 0.45
    assert params("rescue")["w_th"] == 0.8
    assert params("sync_rescue")["w_th"] == 0.78
