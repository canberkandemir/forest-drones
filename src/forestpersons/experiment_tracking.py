"""Required experiment tracking for LogXY training and evaluation scripts.

The adapter imports W&B lazily and requires every integrated entry point to
initialize either an online or offline run before experiment work begins. It
logs only scalar metrics and configuration metadata; datasets, checkpoints,
source code, and other artifacts are never uploaded by this module.
"""

from __future__ import annotations

import argparse
import importlib
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


WANDB_MODES = ("online", "offline")


@dataclass(frozen=True)
class WandbConfig:
    mode: str = field(default_factory=lambda: os.environ.get("WANDB_MODE", "online"))
    project: str = field(default_factory=lambda: os.environ.get("WANDB_PROJECT", "logxy"))
    entity: str | None = field(default_factory=lambda: os.environ.get("WANDB_ENTITY"))
    run_name: str | None = None
    group: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    directory: Path | None = None

    def __post_init__(self) -> None:
        if self.mode not in WANDB_MODES:
            raise ValueError(f"Unsupported W&B mode: {self.mode}")


def add_wandb_arguments(parser: argparse.ArgumentParser) -> None:
    """Add opt-in W&B flags without changing a script's default behavior."""

    parser.add_argument(
        "--wandb-mode",
        choices=WANDB_MODES,
        default=os.environ.get("WANDB_MODE", "online"),
        help="Required tracking mode; defaults to online or WANDB_MODE",
    )
    parser.add_argument(
        "--wandb-project", default=os.environ.get("WANDB_PROJECT", "logxy")
    )
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-tag", action="append", default=[])
    parser.add_argument(
        "--wandb-dir",
        type=Path,
        help="Local W&B run directory; useful for offline logging",
    )


def wandb_config_from_args(args: argparse.Namespace) -> WandbConfig:
    return WandbConfig(
        mode=args.wandb_mode,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.wandb_run_name,
        group=args.wandb_group,
        tags=tuple(args.wandb_tag),
        directory=args.wandb_dir,
    )


def flatten_scalar_metrics(
    values: Mapping[str, Any], prefix: str = ""
) -> dict[str, int | float]:
    """Flatten finite scalar metrics into W&B's slash-separated convention."""

    flattened: dict[str, int | float] = {}
    for key, value in values.items():
        name = f"{prefix}/{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            flattened.update(flatten_scalar_metrics(value, name))
        elif isinstance(value, bool):
            flattened[name] = int(value)
        elif isinstance(value, (int, float)) and math.isfinite(float(value)):
            flattened[name] = value
    return flattened


class ExperimentTracker:
    """Small required wrapper around an online or offline W&B run."""

    def __init__(self, run: Any | None = None) -> None:
        self._run = run
        self._finished = False

    @classmethod
    def start(
        cls,
        tracking: WandbConfig,
        *,
        config: Mapping[str, Any],
        job_type: str,
    ) -> "ExperimentTracker":
        try:
            wandb = importlib.import_module("wandb")
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "W&B tracking was requested but the optional 'wandb' package is not installed"
            ) from exc
        try:
            settings = wandb.Settings(disable_git=True, save_code=False)
            run = wandb.init(
                project=tracking.project,
                entity=tracking.entity,
                name=tracking.run_name,
                group=tracking.group,
                tags=list(tracking.tags),
                dir=str(tracking.directory) if tracking.directory else None,
                mode=tracking.mode,
                job_type=job_type,
                config=dict(config),
                settings=settings,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Required W&B {tracking.mode!r} run could not initialize for "
                f"project {tracking.project!r}; the experiment was not started"
            ) from exc
        if run is None:
            raise RuntimeError(
                "Required W&B tracking returned no run; the experiment was not started"
            )
        return cls(run)

    @property
    def enabled(self) -> bool:
        return self._run is not None

    @property
    def run_id(self) -> str | None:
        return str(self._run.id) if self._run is not None else None

    @property
    def run_url(self) -> str | None:
        if self._run is None:
            return None
        value = getattr(self._run, "url", None)
        return str(value) if value else None

    def log(self, metrics: Mapping[str, Any], *, step: int | None = None) -> None:
        if self._run is None:
            return
        scalars = flatten_scalar_metrics(metrics)
        if scalars:
            self._run.log(scalars, step=step)

    def update_summary(self, metrics: Mapping[str, Any]) -> None:
        if self._run is None:
            return
        self._run.summary.update(flatten_scalar_metrics(metrics))

    def finish(self) -> None:
        if self._run is not None and not self._finished:
            self._run.finish()
            self._finished = True
