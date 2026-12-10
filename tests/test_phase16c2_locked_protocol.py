import json
import sqlite3
import sys
from pathlib import Path

import pytest
from scripts import run_phase16c2_model as runner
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


@pytest.mark.parametrize("failure", ["checkpoint", "resume"])
def test_invalid_inputs_stop_before_tracking(tmp_path, monkeypatch, failure):
    root = Path(__file__).resolve().parents[1]
    ref = next(x for x in json.loads((root/"configs/checkpoints.json").read_text())["checkpoints"]
               if x["id"] == SYSTEMS["frozen"][0])
    out = tmp_path/"outputs/phase16c2_airesq"
    out.mkdir(parents=True)
    (out/"targets.json").write_text('{"images":[]}')
    with sqlite3.connect(out/"frozen.sqlite") as db:
        db.execute("create table metadata(id integer primary key,config text)")
        db.execute("insert into metadata values (1,'different run')")
    def digest(path):
        if path.suffix == ".zip":
            return runner.ARCHIVE_HASH
        if path.suffix == ".pt" and failure == "resume":
            return ref["sha256"]
        return "mismatch"
    monkeypatch.setattr(runner, "sha256_file", digest)
    monkeypatch.setenv("LOGXY_ARTIFACT_ROOT",str(tmp_path))
    monkeypatch.setenv("LOGXY_DATA_ROOT",str(tmp_path/"data"))
    monkeypatch.setattr(sys,"argv",["evaluate","frozen","--device","cpu"])
    monkeypatch.setattr(runner.ExperimentTracker,"start",lambda *a,**kw: pytest.fail("unexpected tracking"))
    with pytest.raises(ValueError,match="digest mismatch" if failure=="checkpoint" else "resume configuration mismatch"):
        runner.main()
