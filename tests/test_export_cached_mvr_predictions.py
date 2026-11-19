from __future__ import annotations

import pytest

from scripts.export_cached_mvr_predictions import checkpoint_model_state


def test_cached_export_accepts_historical_and_frozen_lora_experiment_formats() -> None:
    historical = {"arm": "mvr", "model_state": {"weight": 1}}
    frozen = {
        "experiment": "frozen_vs_lora_full_mvr", "arm": "frozen",
        "head_state": {"weight": 2},
    }
    assert checkpoint_model_state(historical) == {"weight": 1}
    assert checkpoint_model_state(frozen) == {"weight": 2}
    with pytest.raises(ValueError, match="frozen Full-MVR"):
        checkpoint_model_state({"experiment": "frozen_vs_lora_full_mvr", "arm": "lora"})
