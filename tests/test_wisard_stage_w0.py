"""Focused unit tests for MR-03 Stage W0 WiSARD sample adapter and alignment audit."""

from __future__ import annotations

import io
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from forestpersons import rgb_thermal_feasibility as rtf
from forestpersons import wisard as ws


def _make_synthetic_wisard_zip(zip_path: Path) -> None:
    """Create a minimal synthetic WiSARD-like zip with 0-based VIS and 1-based IR."""

    with zipfile.ZipFile(zip_path, "w") as zf:
        vis_dir = "210417_TestFlight_Enterprise_VIS_0003"
        ir_dir = "210417_TestFlight_Enterprise_IR_0004"
        zf.writestr(f"{vis_dir}/count.txt", "number of humans: 2\n number of images: 3")
        zf.writestr(f"{ir_dir}/count.txt", "number of humans: 2\n number of images: 3")
        for idx in range(3):
            vis_img = Image.fromarray(np.full((72, 128, 3), 40 + idx * 20, dtype=np.uint8))
            ir_img = Image.fromarray(np.full((64, 80, 3), 30 + idx * 20, dtype=np.uint8))
            vb, ib = io.BytesIO(), io.BytesIO()
            vis_img.save(vb, format="JPEG")
            ir_img.save(ib, format="JPEG")
            zf.writestr(f"{vis_dir}/{vis_dir}_{idx:08d}.jpeg", vb.getvalue())
            zf.writestr(f"{ir_dir}/{ir_dir}_{idx + 1:08d}.jpeg", ib.getvalue())
            if idx < 2:
                zf.writestr(f"{vis_dir}/{vis_dir}_{idx:08d}.txt", "0 0.50 0.50 0.04 0.06\n")
                zf.writestr(f"{ir_dir}/{ir_dir}_{idx + 1:08d}.txt", "0 0.52 0.51 0.06 0.07\n")
            else:
                zf.writestr(f"{vis_dir}/{vis_dir}_{idx:08d}.txt", "")
                zf.writestr(f"{ir_dir}/{ir_dir}_{idx + 1:08d}.txt", "")


def test_wisard_manifest_adapter_handles_zero_vs_one_based_indexing(tmp_path: Path) -> None:
    zp = tmp_path / "synthetic_wisard.zip"
    _make_synthetic_wisard_zip(zp)
    with ws.WisardArchiveReader(zp) as reader:
        pairs, meta = ws.build_single_flight_pair_manifest(reader, pairing_mode="synchronized_order")
        exact_pairs, _ = ws.build_single_flight_pair_manifest(reader, pairing_mode="exact_frame_id")

    assert len(pairs) == 3
    assert meta["flight_id"] == "210417_TestFlight_Enterprise"
    assert meta["observed_frame_index_offsets"] == [-1]
    assert meta["vis_only_frame_ids"] == [0]
    assert meta["ir_only_frame_ids"] == [3]
    # Exact frame ID mode drops 1 frame from each end (0 and 3)
    assert len(exact_pairs) == 2
    assert pairs[0].rgb_frame_id == 0 and pairs[0].thermal_frame_id == 1
    assert pairs[2].rgb_frame_id == 2 and pairs[2].thermal_frame_id == 3


def test_yolo_label_parsing_and_bounds_checks() -> None:
    boxes, bad, oob = ws.parse_yolo_label_text(
        "0 0.50 0.50 0.10 0.20\n"
        "0 0.99 0.50 0.10 0.10\n"
        "bad line\n"
    )
    assert len(boxes) == 2
    assert bad == 1
    assert oob == 1
    assert boxes[0].is_valid()
    assert not boxes[1].is_valid()
    assert ws.box_iou_norm(boxes[0], boxes[0]) == pytest.approx(1.0)


def test_wisard_feasibility_record_blocks_coordinate_level_fusion() -> None:
    rec = ws.build_wisard_feasibility_record(
        pair_count=264,
        raw_median_iou=0.0,
        raw_median_center_disp_ir_px=22.1,
        has_calibration_metadata=False,
        sync_jitter_r=0.925,
    )
    assert rec["pairing_status"] == "verified_paired_unregistered"
    assert rtf.supports_coordinate_level_fusion(rec) is False


def test_flight_disjoint_split_rejects_single_flight_and_prevents_leakage() -> None:
    with pytest.raises(ValueError, match="at least 4 distinct flights"):
        ws.assign_flight_disjoint_splits([{"flight_id": "single_flight"}])

    flights = [
        {"flight_id": f"flight_{i:02d}", "stratum": "forest" if i % 2 == 0 else "alpine"}
        for i in range(12)
    ]
    splits = ws.assign_flight_disjoint_splits(flights, seed=20261211)
    assert set(splits.values()) == {"train", "calibration", "val", "test_locked"}
    # Build synthetic pair manifest and verify canonical leakage gate passes
    manifest = [
        {
            "pair_id": f"{fid}_001",
            "rgb_path": f"{fid}/vis_001.jpeg",
            "thermal_path": f"{fid}/ir_001.jpeg",
            "split": sp,
            "group_id": fid,
        }
        for fid, sp in splits.items()
    ]
    counts = rtf.validate_pair_manifest(manifest)
    assert sum(counts.values()) == 12

    # Inject intentional flight leakage and verify gate rejects it
    leaked = manifest + [
        {
            "pair_id": "flight_00_leak",
            "rgb_path": "flight_00/vis_002.jpeg",
            "thermal_path": "flight_00/ir_002.jpeg",
            "split": "val" if splits["flight_00"] != "val" else "train",
            "group_id": "flight_00",
        }
    ]
    with pytest.raises(ValueError, match="leaks across splits"):
        rtf.validate_pair_manifest(leaked)


def test_scale_translation_matrix_and_cli_help() -> None:
    mat = ws.scale_translation_matrix(1.5, 1.2, 10.0, -5.0, cx=320.0, cy=256.0)
    # Center maps to (cx + dx, cy + dy)
    p = np.array([320.0, 256.0, 1.0])
    out = mat @ p
    assert out[0] == pytest.approx(330.0)
    assert out[1] == pytest.approx(251.0)

    script = Path(__file__).resolve().parents[1] / "scripts" / "run_mr03_wisard_sample_audit.py"
    if script.exists():
        proc = subprocess.run([sys.executable, str(script), "--help"], capture_output=True, text=True, check=False)
        assert proc.returncode == 0
        assert "--sample-zip" in proc.stdout
