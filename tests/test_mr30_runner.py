"""Integration test with isolated fixture storage, stub models and no research inputs."""

from unittest.mock import Mock
import json
import sys
import scripts.run_mr30_aos_drone_swarm_simulation as m
import numpy as np
from openpyxl import Workbook


def test_mr30_runner_fixture(tmp_path, monkeypatch):
    root = tmp_path
    d = root / "outputs/mr29_multiview_multimodal_simulation"
    c = d / "cache"
    c.mkdir(parents=True)
    old = root / "docs/benchmarks/mr29_multiview_multimodal_simulation_20261213"
    old.mkdir(parents=True)
    for f in ("mr29_environmental_sensitivity", "mr29_sahi_high_altitude"):
        (old / (f + ".csv")).write_text("regime\n")
    wb = Workbook()
    for i in range(74):
        wb.create_sheet()
    wb.save(d / "LogXY_Benchmark_20261213_mr29.xlsx")

    def fake(keys):
        return {k: [dict(box=[14.0, 14.0, 20.0, 20.0], confidence=0.8)] for k in keys}

    ids = [f"cal_{i:02d}_{spec['regime']}" for i, spec in enumerate(m.build_mr29_design()[0])]
    for f in (
        "th_dino_unet_pseudo_all_views",
        "rgb_lora_mvr_all_views",
        "rgb_lora_mvr_integrals",
        "pair_rgb_frozen_views",
        "pair_rgb_frozen_ints",
        "pair_rgb_yolo_views",
        "pair_rgb_yolo_ints",
    ):
        keys = [f"{s}__v{i:02d}" for s in ids for i in range(16)] if f.endswith("views") else ids
        (c / (f + ".json")).write_text(json.dumps({"predictions": fake(keys)}))

    def stub(path, items, device, cache, **kw):
        if not cache.exists():
            cache.write_text(json.dumps(fake([k for k, _ in items])))
        data = json.loads(cache.read_text())
        return data.get("predictions", data), 0.0

    def rgb(*a, **kw):
        return (*stub(*a, **kw), 0.0)

    def yolo(py, path, items, cache, **kw):
        return stub(path, items, None, cache)

    gen = m.generate_paired_rgb_thermal_scene

    def tiny(**kw):
        return gen(**{**kw, "img_w": 48, "img_h": 48})

    def render(*a, **kw):
        return dict(
            thermal_views=np.zeros((16, 48, 48), np.float32), rgb_views=np.zeros((16, 48, 48, 3), np.uint8)
        )

    tracker = Mock(run_id="fixture")
    tracker._run.settings.mode = "online"
    tracker._run.id = tracker._run.name = tracker._run.url = "fixture"

    def checkpoints(d):
        return {
            name: {"path": "fixture", "sha256_12": "fixture"}
            for name in (
                "thermal_yolo11s",
                "thermal_lora_full_mvr",
                "rgb_lora_full_mvr",
                "rgb_frozen_full_mvr",
                "dino_unet_pseudo_16c7",
                "rgb_yolo11s_train5000",
            )
        }

    monkeypatch.setattr(m.ExperimentTracker, "start", Mock(return_value=tracker))
    monkeypatch.setattr(
        sys, "argv", ["fixture", "--data-root", str(root), "--device", "mps", "--wandb-mode", "online"]
    )
    for k, v in dict(
        _REPO_ROOT=root,
        _verify_all_checkpoints=checkpoints,
        generate_paired_rgb_thermal_scene=tiny,
        render_scheduled_swarm_views=render,
        render_paired_rgb_thermal_views=render,
        render_matched_rgb_integral_frame=lambda *a, **kw: a[0][0],
        _run_mvr_rgb_on_images=rgb,
        _run_dino_unet_pseudo_cached=stub,
        _run_yolo_rgb_on_images=yolo,
        _run_thermal_mvr_cached=stub,
        _run_mvr_rgb_sahi_2x2_cached=stub,
    ).items():
        monkeypatch.setattr(m, k, v)
    m.main()
    tracker.finish.assert_called_once()
    out = next((root / "docs/benchmarks").glob("mr30*"))
    summary = json.loads((out / "mr30_summary.json").read_text())
    assert summary["workbook_sheets"] == 77
    assert summary["tracking_views"] == 640
    assert summary["evaluation_views"] == 1968
    assert len(list(out.glob("*.csv"))) == 16
    assert len(list((root / "outputs").glob("mr30*/visualizations/*.png"))) == 10


def test_mr30_cache_aliases_and_resume(tmp_path):
    calls = []

    def stub(ckpt, items, device, path):
        if not path.exists():
            calls.append([k for k, _ in items])
            path.write_text(json.dumps({"predictions": {k: [k] for k, _ in items}}))
        return json.loads(path.read_text())["predictions"], 0.0

    items = [(str(i), np.array([i], dtype=np.int32)) for i in range(257)]
    items.append(("alias", items[0][1].copy()))
    cache = tmp_path / "views.json"
    stub(None, items[:256], None, tmp_path / "views.0.json")
    result, _ = m._resume_views(stub, None, items, None, cache)
    assert result["alias"] == result["0"]
    assert m._resume_views(stub, None, [], None, cache)[0] == result
    assert [len(c) for c in calls] == [256, 1]


def test_mr30_design_seed_matching():
    units = m.build_mr30_units()
    assert len(units) == len({u["unit_id"] for u in units}) == 123
    cal, _ = m.build_mr29_design()
    assert {u["seed"] for u in units}.isdisjoint(x["seed"] for x in cal)
    for rep in range(3):
        group = [u for u in units if u["rep"] == rep]
        assert len({u["seed"] for u in group if u["group"] == "stage2_moving"}) == 1
        assert (
            len(
                {
                    u["seed"]
                    for u in group
                    if u["group"] in ("stage3_aperture", "stage3_formation") and u["occ"] == 0.60
                }
            )
            == 1
        )


def test_mr30_preserves_existing_exports(tmp_path):
    import pytest

    path = tmp_path / "results.csv"
    m._write_csv(path, [{"x": 1}])
    original = path.stat().st_mtime_ns
    m._write_csv(path, [{"x": 1}])
    assert path.stat().st_mtime_ns == original
    with pytest.raises(FileExistsError):
        m._write_csv(path, [{"x": 2}])
    assert path.read_text() == "x\n1\n"
