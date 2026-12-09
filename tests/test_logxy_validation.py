from __future__ import annotations

import argparse
import json

from PIL import Image

from scripts.logxy_validate import validate_checkpoints, validate_dataset


def test_dataset_validation_and_disjointness(tmp_path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    Image.new("RGB", (8, 8)).save(root / "one.png")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": [{"id": 1, "file_name": "one.png"}]}))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"images": [{"id": 2, "file_name": "unused.png"}]}))
    args = argparse.Namespace(
        dataset_root=root, manifest=manifest, disjoint_from=[other],
        open_images=True, strict_id_disjoint=False,
    )
    result = validate_dataset(args)
    assert result["valid"] is True
    assert result["records"] == 1


def test_checkpoint_hash_validation(tmp_path) -> None:
    import hashlib
    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"not-a-real-model")
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    manifest = tmp_path / "checkpoints.json"
    manifest.write_text(json.dumps({"checkpoints": [
        {"id": "synthetic", "path": "model.pt", "sha256": digest}
    ]}))
    result = validate_checkpoints(argparse.Namespace(
        manifest=manifest, checkpoint_root=tmp_path
    ))
    assert result["valid"] is True
