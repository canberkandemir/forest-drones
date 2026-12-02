from __future__ import annotations

import sys
import types
from pathlib import Path

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    atomic_write_json,
    flatten_scalar_metrics,
    redact_sensitive,
    validate_aggregate_table,
)


class FakeRun:
    def __init__(self) -> None:
        self.logged = []
        self.summary = {}
        self.finish_calls = 0
        self.id = "testrun1"
        self.name = "unit-test"
        self.url = "https://wandb.invalid/testrun1"

    def log(self, metrics, step=None) -> None:
        self.logged.append((metrics, step))

    def finish(self) -> None:
        self.finish_calls += 1

    def define_metric(self, *_args, **_kwargs) -> None:
        return None


class FakePlot:
    @staticmethod
    def bar(table, label, value, *, title):
        return {
            "kind": "bar",
            "table": table,
            "label": label,
            "value": value,
            "title": title,
        }


def test_tracking_cannot_be_disabled() -> None:
    try:
        WandbConfig(mode="disabled")
    except ValueError as exc:
        assert "Unsupported W&B mode" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("disabled tracking must be rejected")


def test_offline_tracking_logs_only_finite_scalars(monkeypatch, tmp_path: Path) -> None:
    fake_run = FakeRun()
    captured = {}
    fake_wandb = types.ModuleType("wandb")

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            captured["settings"] = kwargs

    def fake_init(**kwargs):
        captured["init"] = kwargs
        return fake_run

    fake_wandb.Settings = FakeSettings
    fake_wandb.init = fake_init
    fake_wandb.Table = lambda columns, data: {"columns": columns, "data": data}
    fake_wandb.plot = FakePlot()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="offline",
            project="logxy-test",
            run_name="smoke",
            tags=("unit",),
            directory=tmp_path,
            local_root=tmp_path / "tracking",
            phase="tests",
        ),
        config={"seed": 11, "dataset": "synthetic"},
        job_type="train",
    )
    tracker.log(
        {
            "train": {"loss": 0.25, "finite": True, "ignored": "text"},
            "validation": {"AP75": 0.4, "bad": float("nan")},
        },
        step=2,
    )
    tracker.update_summary({"evaluation": {"recall": 0.75}})
    tracker.finish()
    tracker.finish()

    assert captured["init"]["mode"] == "offline"
    assert captured["init"]["config"]["seed"] == 11
    assert captured["settings"] == {"disable_git": True, "save_code": False}
    assert fake_run.logged[0] == (
        {"train/loss": 0.25, "train/finite": 1, "validation/AP75": 0.4},
        2,
    )
    assert any("tables/evaluation_summary" in metrics for metrics, _ in fake_run.logged)
    assert any("charts/evaluation_metric_values" in metrics for metrics, _ in fake_run.logged)
    assert fake_run.summary == {"evaluation/recall": 0.75}
    assert fake_run.finish_calls == 1
    local_dir = tmp_path / "tracking" / "runs" / "tests" / "testrun1"
    assert (local_dir / "config.json").is_file()
    assert (local_dir / "history.csv").is_file()
    assert (local_dir / "metrics.csv").is_file()
    assert (local_dir / "run_metadata.json").is_file()


def test_initialization_failure_is_explicit(monkeypatch) -> None:
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.Settings = lambda **_kwargs: object()

    def fail_init(**_kwargs):
        raise PermissionError("not logged in")

    fake_wandb.init = fail_init
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    try:
        ExperimentTracker.start(
            WandbConfig(mode="online"), config={"seed": 1}, job_type="train"
        )
    except RuntimeError as exc:
        assert "experiment was not started" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("W&B initialization failure must abort")


def test_flatten_scalar_metrics_handles_different_nested_shapes() -> None:
    metrics = flatten_scalar_metrics(
        {
            "train": {"loss": 1.0},
            "visibility": {"20": {"recall": 0.2}, "40": {"recall": 0.4}},
            "sequence": [1, 2, 3],
        }
    )
    assert metrics == {
        "train/loss": 1.0,
        "visibility/20/recall": 0.2,
        "visibility/40/recall": 0.4,
    }


def test_sensitive_configuration_is_redacted(tmp_path: Path) -> None:
    value = redact_sensitive(
        {"seed": 1, "WANDB_API_KEY": "private", "nested": {"token": "private"}}
    )
    assert value == {
        "seed": 1,
        "WANDB_API_KEY": "<redacted>",
        "nested": {"token": "<redacted>"},
    }
    path = tmp_path / "config.json"
    atomic_write_json(path, value)
    assert "private" not in path.read_text(encoding="utf-8")


def test_aggregate_table_rejects_media_and_bad_shapes() -> None:
    validate_aggregate_table(("model", "AP"), (("Frozen", 0.4),))
    for rows in ((("Frozen",),), (("Frozen", object()),)):
        try:
            validate_aggregate_table(("model", "AP"), rows)
        except (ValueError, TypeError):
            pass
        else:  # pragma: no cover
            raise AssertionError("unsafe aggregate table must be rejected")


def test_native_table_is_saved_locally(monkeypatch, tmp_path: Path) -> None:
    fake_run = FakeRun()
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.Settings = lambda **_kwargs: object()
    fake_wandb.init = lambda **_kwargs: fake_run
    fake_wandb.Table = lambda columns, data: {"columns": columns, "data": data}
    fake_wandb.plot = FakePlot()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    tracker = ExperimentTracker.start(
        WandbConfig(mode="offline", local_root=tmp_path, phase="phase-test"),
        config={"seed": 3},
        job_type="evaluation",
    )
    tracker.log_table(
        "benchmark",
        columns=("model", "AP"),
        rows=(("Frozen", 0.4), ("LoRA", 0.41)),
    )
    tracker.finish()
    table = tmp_path / "runs" / "phase-test" / "testrun1" / "tables" / "benchmark.csv"
    assert table.is_file()
    assert "Frozen,0.4" in table.read_text(encoding="utf-8")


def test_finish_builds_native_evaluation_table_from_different_metric_shapes(
    monkeypatch, tmp_path: Path
) -> None:
    fake_run = FakeRun()
    fake_wandb = types.ModuleType("wandb")
    fake_wandb.Settings = lambda **_kwargs: object()
    fake_wandb.init = lambda **_kwargs: fake_run
    fake_wandb.Table = lambda columns, data: {"columns": columns, "data": data}
    fake_wandb.plot = FakePlot()
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)
    tracker = ExperimentTracker.start(
        WandbConfig(mode="offline", local_root=tmp_path, phase="phase-auto"),
        config={"seed": 17},
        job_type="evaluation",
    )
    tracker.update_summary(
        {
            "evaluation": {"AP": 0.41, "AP75": 0.28, "recall": 0.82},
            "visibility": {"20": {"recall": 0.61}},
            "runtime": {"seconds": 12.0},
        }
    )
    tracker.finish()
    tables = tmp_path / "runs" / "phase-auto" / "testrun1" / "tables"
    summary = (tables / "evaluation_summary.csv").read_text(encoding="utf-8")
    metrics = (tables / "evaluation_metric_values.csv").read_text(encoding="utf-8")
    assert "evaluation/AP,0.41" in summary
    assert "visibility/20/recall,0.61" in summary
    assert "runtime/seconds" not in metrics
    assert "evaluation/AP75,0.28" in metrics


def test_training_and_epoch_summaries_can_share_monotonic_optimizer_steps() -> None:
    fake_run = FakeRun()
    tracker = ExperimentTracker(run=fake_run)
    tracker.log_training_step(
        optimizer_step=10,
        epoch=1.0,
        total_loss=0.5,
        learning_rate=3e-4,
    )
    tracker.log({"train": {"epoch_loss": 0.4}}, step=10)
    assert [step for _, step in fake_run.logged] == [10, 10]
