import json
from pathlib import Path

from scripts.run_phase16c2_model import SYSTEMS


def test_locked_source_protocol():
    root = Path(__file__).resolve().parents[1]
    refs = {r["id"]:r for r in json.loads((root/"configs/checkpoints.json").read_text())["checkpoints"]}
    historical = json.loads((root/"configs/phase15_cross_dataset_generalization_20261120.json").read_text())["pop"]["models"]
    for arm,train,threshold in (("lora",3000,.58),("frozen",1000,.61)):
        identity,relative = SYSTEMS[arm]
        old = historical[f"thermal_{arm}_train{train}"]
        assert old["checkpoint"].endswith(relative)
        assert old["source_threshold"] == refs[identity]["threshold"] == threshold
        assert old["checkpoint_sha256"] == refs[identity]["sha256"]
    yolo = refs[SYSTEMS["yolo"][0]]
    assert yolo["threshold"] == .02
    assert yolo["sha256"] == "92258ecd8701c4f252e780ad55cfac4513cfab0d573dc6081b981b298f2e9245"
