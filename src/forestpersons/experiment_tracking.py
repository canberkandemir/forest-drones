"""Required W&B tracking with safe local research evidence storage.

The module keeps online W&B initialization mandatory by default, while also
writing configuration, scalar history, summaries, aggregate tables and run
provenance to a versioned local directory. Only explicitly constructed
aggregate scalar tables may be sent to W&B. Datasets, images, predictions,
annotations, feature caches and checkpoints are never uploaded here.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


WANDB_MODES = ("online", "offline")
DEFAULT_LOCAL_TRACKING_ROOT = Path(
    os.environ.get(
        "LOGXY_EXPERIMENT_TRACKING_ROOT",
        "/Users/canberk/Desktop/LogXY/experiment_tracking",
    )
)
_SENSITIVE_KEY = re.compile(
    r"(?:api[_-]?key|token|password|passwd|secret|credential|authorization|cookie)",
    re.IGNORECASE,
)
_SCALAR_TYPES = (str, int, float, bool, type(None))
_EVALUATION_METRIC = re.compile(
    r"(?:^|/)(?:AP|AP50|AP75|AR100|AR@100|precision|recall|R20|R40|R70|R100|"
    r"FP_per_image|FP/image|Dice|IoU|mIoU)$",
    re.IGNORECASE,
)


DETECTION_BENCHMARK_COLUMNS = (
    "model",
    "backbone",
    "detection_head",
    "training_dataset",
    "evaluation_dataset",
    "training_budget",
    "evaluation_split",
    "AP",
    "AP50",
    "AP75",
    "AR100",
    "precision",
    "recall",
    "R20",
    "R40",
    "R70",
    "R100",
    "FP_per_image",
    "confidence_threshold",
    "inference_latency_ms",
    "memory_bytes",
    "run_id",
    "protocol_group",
    "source_file",
)
VISIBILITY_COLUMNS = (
    "model",
    "dataset",
    "split",
    "visibility",
    "ground_truth",
    "true_positives",
    "false_negatives",
    "recall",
    "run_id",
)
SUBGROUP_COLUMNS = (
    "model",
    "dataset",
    "split",
    "metadata_type",
    "category",
    "ground_truth",
    "recall",
    "error_statistic",
    "run_id",
)
SIZE_COLUMNS = (
    "model",
    "dataset",
    "split",
    "size_category",
    "ground_truth",
    "recall",
    "localization_statistic",
    "run_id",
)
DOMAIN_ADAPTATION_COLUMNS = (
    "source_dataset",
    "target_dataset",
    "adaptation_strategy",
    "training_budget",
    "source_AP",
    "source_recall",
    "source_FP_per_image",
    "target_AP",
    "target_recall",
    "target_FP_per_image",
    "source_retention",
    "run_id",
)
TTA_COLUMNS = (
    "model",
    "dataset",
    "split",
    "configuration",
    "scale_factors",
    "fusion_method",
    "AP",
    "AP75",
    "recall",
    "FP_per_image",
    "latency_ms",
    "run_id",
)
TRAINING_STRATEGY_COLUMNS = (
    "model",
    "dataset",
    "split",
    "strategy",
    "training_budget",
    "AP",
    "AP75",
    "recall",
    "R20",
    "R40",
    "FP_per_image",
    "run_id",
)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_component(value: str | None, fallback: str) -> str:
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", value or "").strip("._")
    return text or fallback


def redact_sensitive(value: Any, *, key: str = "") -> Any:
    """Return a JSON-safe copy with credential-like values redacted."""

    if key and _SENSITIVE_KEY.search(key):
        return "<redacted>"
    if isinstance(value, Mapping):
        return {str(k): redact_sensitive(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [redact_sensitive(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def atomic_write_json(path: Path, value: Any) -> None:
    _atomic_text(
        path,
        json.dumps(redact_sensitive(value), indent=2, sort_keys=True, allow_nan=False)
        + "\n",
    )


def atomic_write_csv(
    path: Path, columns: Sequence[str], rows: Iterable[Mapping[str, Any]]
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            for row in rows:
                writer.writerow({key: redact_sensitive(row.get(key)) for key in columns})
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def validate_aggregate_table(
    columns: Sequence[str], rows: Sequence[Sequence[Any]], *, max_rows: int = 20_000
) -> None:
    """Reject media, tensors and malformed rows before any W&B table upload."""

    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Aggregate table columns must be non-empty and unique")
    if len(rows) > max_rows:
        raise ValueError(f"Aggregate table exceeds the {max_rows}-row safety limit")
    width = len(columns)
    for row_number, row in enumerate(rows, start=1):
        if len(row) != width:
            raise ValueError(f"Aggregate table row {row_number} has the wrong width")
        for value in row:
            if not isinstance(value, _SCALAR_TYPES):
                raise TypeError(
                    "Aggregate W&B tables may contain only scalar text/numeric values"
                )
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Aggregate W&B tables cannot contain non-finite values")


@dataclass(frozen=True)
class WandbConfig:
    mode: str = field(default_factory=lambda: os.environ.get("WANDB_MODE", "online"))
    project: str = field(default_factory=lambda: os.environ.get("WANDB_PROJECT", "logxy"))
    entity: str | None = field(default_factory=lambda: os.environ.get("WANDB_ENTITY"))
    run_name: str | None = None
    group: str | None = None
    tags: tuple[str, ...] = field(default_factory=tuple)
    directory: Path | None = None
    local_root: Path = field(default_factory=lambda: DEFAULT_LOCAL_TRACKING_ROOT)
    phase: str = "unclassified"
    retrospective_reporting: bool = False

    def __post_init__(self) -> None:
        if self.mode not in WANDB_MODES:
            raise ValueError(f"Unsupported W&B mode: {self.mode}")


def add_wandb_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--wandb-mode",
        choices=WANDB_MODES,
        default=os.environ.get("WANDB_MODE", "online"),
        help="Required tracking mode; defaults to online or WANDB_MODE",
    )
    parser.add_argument("--wandb-project", default=os.environ.get("WANDB_PROJECT", "logxy"))
    parser.add_argument("--wandb-entity", default=os.environ.get("WANDB_ENTITY"))
    parser.add_argument("--wandb-run-name")
    parser.add_argument("--wandb-group")
    parser.add_argument("--wandb-tag", action="append", default=[])
    parser.add_argument("--wandb-dir", type=Path, help="W&B SDK run directory")
    parser.add_argument(
        "--tracking-local-root",
        type=Path,
        default=DEFAULT_LOCAL_TRACKING_ROOT,
        help="Versioned local experiment evidence root outside Git",
    )
    parser.add_argument("--tracking-phase", default="unclassified")


def wandb_config_from_args(args: argparse.Namespace) -> WandbConfig:
    return WandbConfig(
        mode=args.wandb_mode,
        project=args.wandb_project,
        entity=args.wandb_entity,
        run_name=args.wandb_run_name,
        group=args.wandb_group,
        tags=tuple(args.wandb_tag),
        directory=args.wandb_dir,
        local_root=args.tracking_local_root,
        phase=args.tracking_phase,
    )


def flatten_scalar_metrics(
    values: Mapping[str, Any], prefix: str = ""
) -> dict[str, int | float]:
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
    """Required W&B run wrapper with local, versioned evidence capture."""

    def __init__(
        self,
        run: Any | None = None,
        *,
        wandb_module: Any | None = None,
        tracking: WandbConfig | None = None,
        config: Mapping[str, Any] | None = None,
        job_type: str | None = None,
    ) -> None:
        self._run = run
        self._wandb = wandb_module
        self._tracking = tracking
        self._finished = False
        self._history: list[dict[str, Any]] = []
        self._summary: dict[str, int | float] = {}
        self._tables: dict[str, Path] = {}
        self._charts: list[dict[str, Any]] = []
        self._started_at = _utc_now()
        self._config = redact_sensitive(dict(config or {}))
        self._job_type = job_type
        self._local_dir: Path | None = None
        if run is not None and tracking is not None:
            phase = _safe_component(tracking.phase, "unclassified")
            run_id = _safe_component(str(run.id), "unknown_run")
            self._local_dir = tracking.local_root / "runs" / phase / run_id
            self._local_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_json(self._local_dir / "config.json", self._config)
            self._write_metadata(state="running")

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
                "W&B tracking is required but the 'wandb' package is not installed"
            ) from exc
        safe_config = redact_sensitive(dict(config))
        safe_config["tracking/retrospective_reporting"] = bool(
            tracking.retrospective_reporting
        )
        safe_config["tracking/local_export_enabled"] = True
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
                config=safe_config,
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
        tracker = cls(
            run,
            wandb_module=wandb,
            tracking=tracking,
            config=safe_config,
            job_type=job_type,
        )
        try:
            run.define_metric("optimizer_step")
            run.define_metric("epoch")
            run.define_metric("train/*", step_metric="optimizer_step")
            run.define_metric("epoch_metrics/*", step_metric="epoch")
        except (AttributeError, TypeError):
            pass
        return tracker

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

    @property
    def local_dir(self) -> Path | None:
        return self._local_dir

    def _write_metadata(self, *, state: str) -> None:
        if self._local_dir is None:
            return
        atomic_write_json(
            self._local_dir / "run_metadata.json",
            {
                "run_id": self.run_id,
                "run_url": self.run_url,
                "run_name": getattr(self._run, "name", None),
                "project": self._tracking.project if self._tracking else None,
                "entity": self._tracking.entity if self._tracking else None,
                "mode": self._tracking.mode if self._tracking else None,
                "phase": self._tracking.phase if self._tracking else None,
                "job_type": self._job_type,
                "retrospective_reporting": bool(
                    self._tracking.retrospective_reporting if self._tracking else False
                ),
                "started_at": self._started_at,
                "updated_at": _utc_now(),
                "state": state,
                "local_tables": {key: str(value) for key, value in self._tables.items()},
                "native_charts": self._charts,
            },
        )

    def log(self, metrics: Mapping[str, Any], *, step: int | None = None) -> None:
        if self._run is None:
            return
        scalars = flatten_scalar_metrics(metrics)
        if not scalars:
            return
        self._run.log(scalars, step=step)
        row: dict[str, Any] = {"logged_at": _utc_now()}
        if step is not None:
            row["wandb_step"] = step
        row.update(scalars)
        self._history.append(row)

    def log_training_step(
        self,
        *,
        optimizer_step: int,
        epoch: float,
        total_loss: float,
        classification_loss: float | None = None,
        regression_loss: float | None = None,
        centerness_loss: float | None = None,
        learning_rate: float | None = None,
        gradient_norm: float | None = None,
        source_loss: float | None = None,
        target_loss: float | None = None,
        training_exposure: int | None = None,
        unique_image_exposure: int | None = None,
        duration_seconds: float | None = None,
        memory_bytes: int | None = None,
    ) -> None:
        metrics: dict[str, Any] = {
            "optimizer_step": optimizer_step,
            "epoch": epoch,
            "train": {
                "loss": total_loss,
                "classification_loss": classification_loss,
                "regression_loss": regression_loss,
                "centerness_loss": centerness_loss,
                "learning_rate": learning_rate,
                "gradient_norm": gradient_norm,
                "source_loss": source_loss,
                "target_loss": target_loss,
                "training_exposure": training_exposure,
                "unique_image_exposure": unique_image_exposure,
                "duration_seconds": duration_seconds,
                "memory_bytes": memory_bytes,
            },
        }
        self.log(metrics, step=optimizer_step)

    def update_summary(self, metrics: Mapping[str, Any]) -> None:
        if self._run is None:
            return
        scalars = flatten_scalar_metrics(metrics)
        self._run.summary.update(scalars)
        self._summary.update(scalars)
        if self._local_dir is not None:
            atomic_write_json(self._local_dir / "summary.json", self._summary)

    def log_table(
        self,
        name: str,
        *,
        columns: Sequence[str],
        rows: Sequence[Sequence[Any]],
    ) -> Any:
        if self._run is None or self._wandb is None:
            return None
        validate_aggregate_table(columns, rows)
        safe_name = _safe_component(name, "table")
        table = self._wandb.Table(columns=list(columns), data=[list(row) for row in rows])
        self._run.log({f"tables/{safe_name}": table})
        if self._local_dir is not None:
            path = self._local_dir / "tables" / f"{safe_name}.csv"
            atomic_write_csv(
                path,
                columns,
                (dict(zip(columns, row, strict=True)) for row in rows),
            )
            self._tables[safe_name] = path
            self._write_metadata(state="running")
        return table

    def log_native_bar(
        self,
        name: str,
        table: Any,
        *,
        label: str,
        value: str,
        title: str,
    ) -> None:
        if self._run is None or self._wandb is None:
            return
        plot = self._wandb.plot.bar(table, label, value, title=title)
        key = f"charts/{_safe_component(name, 'bar')}"
        self._run.log({key: plot})
        self._charts.append(
            {"key": key, "type": "wandb.plot.bar", "title": title, "provenance": "native_wandb"}
        )
        self._write_metadata(state="running")

    def log_native_line(
        self,
        name: str,
        table: Any,
        *,
        x: str,
        y: str,
        title: str,
    ) -> None:
        if self._run is None or self._wandb is None:
            return
        plot = self._wandb.plot.line(table, x, y, title=title)
        key = f"charts/{_safe_component(name, 'line')}"
        self._run.log({key: plot})
        self._charts.append(
            {"key": key, "type": "wandb.plot.line", "title": title, "provenance": "native_wandb"}
        )
        self._write_metadata(state="running")

    def finish(self) -> None:
        if self._run is None or self._finished:
            return
        # Every completed run gets a native, aggregate evaluation table without
        # requiring each entry point to duplicate W&B presentation code.  The
        # values are the exact finite scalars already written to run.summary;
        # no metrics are derived or fabricated here.
        if self._summary and "evaluation_summary" not in self._tables:
            summary_rows = [
                (key, value) for key, value in sorted(self._summary.items())
            ]
            self.log_table(
                "evaluation_summary",
                columns=("metric", "value"),
                rows=summary_rows,
            )
        evaluation_rows = [
            (key, value)
            for key, value in sorted(self._summary.items())
            if _EVALUATION_METRIC.search(key)
        ]
        if evaluation_rows and "evaluation_metric_values" not in self._tables:
            table = self.log_table(
                "evaluation_metric_values",
                columns=("metric", "value"),
                rows=evaluation_rows,
            )
            if table is not None and hasattr(getattr(self._wandb, "plot", None), "bar"):
                self.log_native_bar(
                    "evaluation_metric_values",
                    table,
                    label="metric",
                    value="value",
                    title="Evaluation metrics",
                )
        if self._local_dir is not None:
            history_columns: list[str] = []
            for row in self._history:
                for key in row:
                    if key not in history_columns:
                        history_columns.append(key)
            if history_columns:
                atomic_write_csv(
                    self._local_dir / "history.csv", history_columns, self._history
                )
            summary_rows = [
                {"metric": key, "value": value}
                for key, value in sorted(self._summary.items())
            ]
            atomic_write_csv(
                self._local_dir / "metrics.csv", ("metric", "value"), summary_rows
            )
            atomic_write_json(self._local_dir / "summary.json", self._summary)
            self._write_metadata(state="finished")
        self._run.finish()
        self._finished = True
