from __future__ import annotations

import json

import pytest
import torch

from forestpersons.paths import ProjectPaths, load_json_config
from forestpersons.runtime import select_device, validate_precision


def test_cpu_selection_is_explicit() -> None:
    assert select_device("cpu") == torch.device("cpu")


def test_auto_selection_priority(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert select_device("auto") == torch.device("cuda:0")


def test_unavailable_cuda_is_not_silent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA is unavailable"):
        select_device("cuda:0")


def test_mixed_precision_requires_cuda() -> None:
    with pytest.raises(ValueError, match="only for CUDA"):
        validate_precision("fp16", torch.device("cpu"))


def test_project_paths_have_portable_defaults(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    for name in (
        "LOGXY_DATA_ROOT", "LOGXY_OUTPUT_ROOT", "LOGXY_CHECKPOINT_ROOT",
        "LOGXY_FEATURE_CACHE_ROOT", "LOGXY_EXPERIMENT_TRACKING_ROOT",
    ):
        monkeypatch.delenv(name, raising=False)
    paths = ProjectPaths.from_environment(tmp_path)
    assert paths.data == tmp_path / "data"
    assert paths.tracking == tmp_path / "outputs" / "experiment_tracking"


def test_config_expands_environment(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("LOGXY_TEST_PATH", str(tmp_path))
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"path": "${LOGXY_TEST_PATH}/data"}))
    assert load_json_config(config)["path"] == f"{tmp_path}/data"
