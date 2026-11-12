import json
import subprocess
import sys
from pathlib import Path

from scripts.prepare_forestpersons_scene_disjoint_test import scene


def test_scene_uses_folder_not_numeric_image_id():
    assert scene("168_FPV_Person_summer_forest/frame.jpg") == "168_FPV_Person_summer_forest"


def test_manifest_selection_is_scene_disjoint_and_gt_independent(tmp_path: Path):
    root = tmp_path / "data"
    (root / "annotations").mkdir(parents=True)
    (root / "images/train_scene").mkdir(parents=True)
    (root / "images/prior_scene").mkdir(parents=True)
    (root / "images/fresh_scene").mkdir(parents=True)
    for name in ("train_scene/a.jpg", "prior_scene/b.jpg", "fresh_scene/c.jpg"):
        (root / "images" / name).write_bytes(b"image-present")
    coco = {
        "images": [
            {"id": 1, "file_name": "train_scene/a.jpg"},
            {"id": 1, "file_name": "prior_scene/b.jpg"},
            {"id": 2, "file_name": "fresh_scene/c.jpg"},
        ],
        "annotations": [
            {"id": 9, "image_id": 2, "attributes": {"visibility_level": 20}}
        ],
    }
    (root / "annotations/val.json").write_text(json.dumps(coco))
    train = tmp_path / "train.json"; prior = tmp_path / "prior.json"; output = tmp_path / "out.json"
    train.write_text(json.dumps({"images": [{"image_id": 1, "file_name": "train_scene/x.jpg"}]}))
    prior.write_text(json.dumps({"images": [{"image_id": 999, "file_name": "prior_scene/y.jpg"}]}))
    subprocess.run(
        [sys.executable, "scripts/prepare_forestpersons_scene_disjoint_test.py",
         "--root", str(root), "--train-manifest", str(train),
         "--prior-eval-manifest", str(prior), "--output", str(output)],
        check=True, cwd=Path(__file__).parents[1], capture_output=True, text=True,
    )
    result = json.loads(output.read_text())
    assert [item["file_name"] for item in result["images"]] == ["fresh_scene/c.jpg"]
    assert result["selection"]["scene_overlap_with_train"] == 0
    assert result["selection"]["visibility_counts"] == {"20": 1}
