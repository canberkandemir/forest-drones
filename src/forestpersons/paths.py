"""Portable path configuration for LogXY.

Environment variables are optional.  Repository-local defaults never contain
personal paths; large data and artifacts can be placed anywhere by setting the
corresponding variables or by passing explicit CLI arguments.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


_ENV_PATTERN = re.compile(r"\$\{([A-Z][A-Z0-9_]*)\}")


def repository_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _env_path(name: str, fallback: Path) -> Path:
    value = os.environ.get(name)
    return Path(value).expanduser().resolve() if value else fallback.resolve()


@dataclass(frozen=True)
class ProjectPaths:
    repository: Path
    data: Path
    outputs: Path
    checkpoints: Path
    feature_cache: Path
    tracking: Path

    @classmethod
    def from_environment(cls, root: Path | None = None) -> "ProjectPaths":
        repo = (root or repository_root()).resolve()
        outputs = _env_path("LOGXY_OUTPUT_ROOT", repo / "outputs")
        return cls(
            repository=repo,
            data=_env_path("LOGXY_DATA_ROOT", repo / "data"),
            outputs=outputs,
            checkpoints=_env_path("LOGXY_CHECKPOINT_ROOT", repo / "models"),
            feature_cache=_env_path("LOGXY_FEATURE_CACHE_ROOT", outputs / "feature_cache"),
            tracking=_env_path("LOGXY_EXPERIMENT_TRACKING_ROOT", outputs / "experiment_tracking"),
        )

    def as_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in vars(self).items()}


def expand_environment(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: expand_environment(item) for key, item in value.items()}
    if isinstance(value, list):
        return [expand_environment(item) for item in value]
    if isinstance(value, str):
        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            if name not in os.environ:
                raise ValueError(f"Configuration requires unset environment variable {name}")
            return os.environ[name]
        return _ENV_PATTERN.sub(replace, value)
    return value


def load_json_config(path: str | Path) -> dict[str, Any]:
    config_path = Path(path)
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {config_path}")
    return expand_environment(payload)
