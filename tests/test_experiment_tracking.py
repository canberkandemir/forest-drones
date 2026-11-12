from __future__ import annotations

import sys
import types
from pathlib import Path

from forestpersons.experiment_tracking import (
    ExperimentTracker,
    WandbConfig,
    flatten_scalar_metrics,
)


class FakeRun:
    def __init__(self) -> None:
        self.logged = []
        self.summary = {}
        self.finish_calls = 0

    def log(self, metrics, step=None) -> None:
        self.logged.append((metrics, step))

    def finish(self) -> None:
        self.finish_calls += 1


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
    monkeypatch.setitem(sys.modules, "wandb", fake_wandb)

    tracker = ExperimentTracker.start(
        WandbConfig(
            mode="offline",
            project="logxy-test",
            run_name="smoke",
            tags=("unit",),
            directory=tmp_path,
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
    assert fake_run.logged == [
        ({"train/loss": 0.25, "train/finite": 1, "validation/AP75": 0.4}, 2)
    ]
    assert fake_run.summary == {"evaluation/recall": 0.75}
    assert fake_run.finish_calls == 1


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
