from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

from forestpersons.segmentation import DinoUNetInspired
from scripts.infer_logxy import (
    build_parser as build_infer_parser,
    predict_with_optional_sahi,
    render_detections,
)
from scripts.logxy_validate import validate_checkpoints
from scripts.prepare_full_dataset_manifests import main as prepare_manifests_main
from scripts.train_dino_unet import (
    DinoUNetDetectionDataset,
    assert_disjoint_splits,
    build_parser as build_dino_unet_parser,
    load_coco_records,
)


REPO_ROOT = Path(__file__).resolve().parents[1]


class _TinyBackbone(nn.Module):
    def __init__(self, hidden_size: int = 32) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.proj = nn.Conv2d(3, hidden_size, kernel_size=16, stride=16)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True):
        grid = self.proj(pixel_values)
        b, c, h, w = grid.shape
        tokens = grid.flatten(2).transpose(1, 2)
        hidden_states = tuple(tokens for _ in range(13))
        return SimpleNamespace(hidden_states=hidden_states)


def test_checkpoints_manifest_tiers_and_hashes(tmp_path: Path) -> None:
    manifest_path = REPO_ROOT / "configs/checkpoints.json"
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = payload["checkpoints"]
    core_ids = {e["id"] for e in entries if e.get("tier") == "core"}
    expected_core = {
        "rgb_frozen_full_mvr",
        "rgb_lora_full_mvr",
        "rgb_yolo11s_train5000",
        "thermal_frozen_full_mvr_train1000",
        "thermal_lora_full_mvr_train3000",
        "thermal_yolo11s_train1000",
        "thermal_pop_adapted_full_mvr",
    }
    assert core_ids == expected_core
    assert len(entries) >= 11
    for entry in entries:
        assert len(entry["sha256"]) == 64
        int(entry["sha256"], 16)

    # Verify --tier core validates only core files
    fake_core = tmp_path / "core.pt"
    fake_core.write_bytes(b"core-weights")
    fake_manifest = tmp_path / "manifest.json"
    fake_manifest.write_text(
        json.dumps(
            {
                "checkpoints": [
                    {
                        "id": "core_one",
                        "tier": "core",
                        "path": "core.pt",
                        "sha256": hashlib.sha256(b"core-weights").hexdigest(),
                    },
                    {
                        "id": "ext_missing",
                        "tier": "extended",
                        "path": "missing.pt",
                        "sha256": "0" * 64,
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    core_res = validate_checkpoints(
        argparse.Namespace(manifest=fake_manifest, checkpoint_root=tmp_path, tier="core")
    )
    assert core_res["valid"] is True
    all_res = validate_checkpoints(
        argparse.Namespace(manifest=fake_manifest, checkpoint_root=tmp_path, tier="all")
    )
    assert all_res["valid"] is False


def test_infer_parser_sahi_and_visualization(tmp_path: Path) -> None:
    parser = build_infer_parser()
    args = parser.parse_args(
        [
            "--model", "dino_unet",
            "--modality", "thermal",
            "--checkpoint", str(tmp_path / "ckpt.pt"),
            "--input", str(tmp_path / "img.png"),
            "--output", str(tmp_path / "out.json"),
            "--threshold", "0.5",
            "--mask-threshold", "0.4",
            "--sahi-tiles", "full+2x2",
            "--sahi-overlap", "0.20",
            "--visualize-dir", str(tmp_path / "vis"),
            "--track-wandb",
        ]
    )
    assert args.model == "dino_unet"
    assert args.sahi_tiles == "full+2x2"
    assert args.track_wandb is True

    img = Image.new("RGB", (64, 64), color=(20, 20, 20))
    calls: list[tuple[int, int]] = []

    def fake_predict(crop: Image.Image, thr: float, nms: float, topk: int):
        calls.append(crop.size)
        return [{"box": [2.0, 2.0, 10.0, 10.0], "confidence": 0.9}]

    dets = predict_with_optional_sahi(
        img,
        fake_predict,
        threshold=0.5,
        nms_threshold=0.5,
        topk=50,
        sahi_tiles="full+2x2",
        sahi_overlap=0.20,
    )
    assert len(calls) == 5  # 1 full + 4 tiles
    assert len(dets) >= 1

    vis_path = tmp_path / "vis/sample_pred.png"
    render_detections(img, dets, vis_path)
    assert vis_path.is_file()


def test_dino_unet_dataset_rgb_and_thermal_and_split_guard(tmp_path: Path) -> None:
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    arr = np.zeros((64, 64, 3), dtype=np.uint8)
    arr[20:44, 24:40, :] = 220
    Image.fromarray(arr).save(img_dir / "s1.png")
    Image.fromarray(arr).save(img_dir / "s2.png")

    coco = {
        "images": [
            {"id": 1, "file_name": "s1.png", "width": 64, "height": 64},
            {"id": 2, "file_name": "s2.png", "width": 64, "height": 64},
        ],
        "annotations": [
            {"id": 10, "image_id": 1, "category_id": 1, "bbox": [24, 20, 16, 24]},
            {"id": 11, "image_id": 2, "category_id": 1, "bbox": [24, 20, 16, 24]},
        ],
        "categories": [{"id": 1, "name": "person"}],
    }
    ann_path = tmp_path / "train.json"
    ann_path.write_text(json.dumps(coco), encoding="utf-8")

    imgs, anns = load_coco_records(ann_path)
    assert len(imgs) == 2

    rgb_ds = DinoUNetDetectionDataset(
        img_dir, imgs, anns, modality="rgb", mask_mode="box_mask", image_size=(64, 64)
    )
    rgb_sample = rgb_ds[0]
    assert rgb_sample["image"].shape == (3, 64, 64)
    assert rgb_sample["mask"].shape == (1, 64, 64)
    assert rgb_sample["fill_ratio"] == pytest.approx(1.0)

    th_ds = DinoUNetDetectionDataset(
        img_dir, imgs, anns, modality="thermal", mask_mode="thermal_pseudo_mask", image_size=(64, 64)
    )
    th_sample = th_ds[0]
    assert th_sample["image"].shape == (3, 64, 64)
    assert float(th_sample["mask"].sum()) > 0.0

    with pytest.raises(ValueError, match="thermal_pseudo_mask requires"):
        DinoUNetDetectionDataset(
            img_dir, imgs, anns, modality="rgb", mask_mode="thermal_pseudo_mask"
        )

    with pytest.raises(ValueError, match="Split leakage"):
        assert_disjoint_splits({"train": [imgs[0]], "val": [imgs[0]]})

    # Tiny DinoUNetInspired forward pass & trainable state round-trip
    model = DinoUNetInspired(_TinyBackbone(hidden_size=32), hidden_size=32, adapter_dim=16, fapm_rank=8, decoder_channels=(8, 16, 16, 32))
    out = model(rgb_sample["image"].unsqueeze(0))
    assert out.shape == (1, 1, 64, 64)
    state = model.trainable_state_dict()
    model.load_trainable_state_dict(state)

    parser = build_dino_unet_parser()
    assert parser.parse_args(
        [
            "--modality", "rgb",
            "--mask-mode", "box_mask",
            "--image-root", str(img_dir),
            "--train-annotations", str(ann_path),
            "--calibration-annotations", str(ann_path),
            "--val-annotations", str(ann_path),
            "--output-dir", str(tmp_path / "out"),
        ]
    ).modality == "rgb"


@pytest.mark.parametrize("dataset", ["forestpersons", "forestpersons_ir", "pop"])
def test_prepare_full_dataset_manifests(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dataset: str) -> None:
    ds_root = tmp_path / dataset
    out_dir = tmp_path / f"manifests_{dataset}"
    if dataset in {"forestpersons", "forestpersons_ir"}:
        (ds_root / "annotations").mkdir(parents=True)
        train_imgs = [
            {"id": 1, "file_name": "seqA/img1.png", "width": 64, "height": 64},
            {"id": 2, "file_name": "seqA/img2.png", "width": 64, "height": 64},
            {"id": 3, "file_name": "056_FPV_Person_summer_forest/img3.png", "width": 64, "height": 64},
        ]
        val_imgs = [{"id": 4, "file_name": "seqV/img4.png", "width": 64, "height": 64}]
        test_imgs = [{"id": 5, "file_name": "seqT/img5.png", "width": 64, "height": 64}]
        for name, imgs in (("train", train_imgs), ("val", val_imgs), ("test", test_imgs)):
            (ds_root / "annotations" / f"{name}.json").write_text(
                json.dumps({"images": imgs, "annotations": [], "categories": [{"id": 1, "name": "person"}]}),
                encoding="utf-8",
            )
    else:
        for split, imgs in (
            ("train", [{"id": 1, "file_name": "F1_001.jpg", "width": 64, "height": 64}]),
            (
                "val",
                [
                    {"id": 2, "file_name": "F13_001.jpg", "width": 64, "height": 64},
                    {"id": 3, "file_name": "F15_001.jpg", "width": 64, "height": 64},
                ],
            ),
            ("test", [{"id": 4, "file_name": "T1_001.jpg", "width": 64, "height": 64}]),
        ):
            ann_dir = ds_root / split / "Annotations"
            ann_dir.mkdir(parents=True)
            (ann_dir / f"{split}.json").write_text(
                json.dumps({"images": imgs, "annotations": [], "categories": [{"id": 1, "name": "person"}]}),
                encoding="utf-8",
            )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "prepare_full_dataset_manifests.py",
            "--dataset", dataset,
            "--dataset-root", str(ds_root),
            "--output-dir", str(out_dir),
        ],
    )
    prepare_manifests_main()
    audit = json.loads((out_dir / "manifest_audit.json").read_text(encoding="utf-8"))
    assert audit["official_splits_preserved"] is True
    for pair, stats in audit["overlap_audit"].items():
        assert stats["shared_files"] == 0, f"Unexpected overlap in {pair}"


def test_maintained_scripts_have_no_personal_default_paths() -> None:
    checked = [
        "scripts/infer_logxy.py",
        "scripts/train_dino_unet.py",
        "scripts/prepare_full_dataset_manifests.py",
        "scripts/run_phase16c4_unsupervised_calibration.py",
        "scripts/run_phase16c5_thermal_sahi.py",
        "scripts/run_phase16c6_dino_unet_thermal.py",
    ]
    for rel in checked:
        text = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "/Users/canberk" not in text, f"Personal path found in {rel}"
        proc = subprocess.run(
            [sys.executable, str(REPO_ROOT / rel), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"--help failed for {rel}: {proc.stderr}"
