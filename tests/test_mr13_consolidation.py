import csv
from pathlib import Path
from scripts.mr13.consolidate import normalize, paired, pick


def test_unknown_recall_and_zero():
    r = normalize(
        Path("docs/benchmarks/phase1_example.csv"),
        2,
        {"recall": "0", "AP": "0.4", "AP50": "nan"},
        "id",
        "",
    )
    assert r["legacy_recall"] == "0"
    assert all(r[x] == "" for x in ("AP25", "AP50", "COCO_AP", "R25", "R50", "R75"))
    assert pick({"x": 0}, "x") == 0


def test_loso_not_ranked():
    r = normalize(
        Path("docs/benchmarks/mr28_pipeline_comparison.csv"),
        2,
        {"LOSO_R25": "0.7", "FROC25_0425": "0.9", "LOSO_FP25": "0.5"},
        "c",
        "",
    )
    assert r["R25"] == "" and r["LOSO_R25"] == "0.7" and r["FROC25_0425"] == "0.9"
    assert r["FP25"] == "" and float(r["LOSO_FP25"]) > 0.425


def test_scene_resampling():
    assert paired([0] * 6) == [0, 0, 0]
    assert paired([0.125] * 6) == [12.5] * 3
    assert paired([-0.1, 0, 0, 0, 0, 0.1])[0] == 0


def test_curated_tables():
    for p in Path("scripts/mr13").glob("*.psv"):
        with p.open() as f:
            h, *records = csv.reader(f, delimiter="|")
        assert records and all(len(r) == len(h) for r in records), p


def test_tracking_role_precedence(tmp_path, monkeypatch):
    from scripts.mr13 import consolidate as module

    exp = tmp_path / "experiment_tracking/exports/20261208T225440Z"
    exp.mkdir(parents=True)
    (exp / "wandb_runs.csv").write_text("run_id,accepted_primary\nrun12345,True\n")
    monkeypatch.setattr(module, "D", tmp_path)
    runs = [
        [key, "trial", state, "", "", "", {}, {}, ""]
        for key, state in [
            ("run12345", "finished"),
            ("old12345", "finished"),
            ("bad12345", "failed"),
        ]
    ]
    reg = [
        dict(
            id="E001",
            status="completed",
            metrics_or_notes="run12345 bad12345 prior aborted old12345",
        )
    ]
    rows = module.reconcile(reg, runs, [["run12345", 0, 0, 0, 0, "True"]], [])
    assert [r["role"] for r in rows] == [
        "primary accepted",
        "interrupted",
        "failed or crashed",
    ]


def test_legacy_inventory_is_subset():
    b = Path("docs/benchmarks")
    from scripts.mr13.consolidate import read

    historic = read(next(b.glob("phase1_experiment_inventory*csv")))
    current = read("docs/experiment_registry/experiments.csv")
    assert {r["experiment"] for r in historic} <= {r["experiment"] for r in current}
