"""Focused unit tests for MR-20B Through-Foliage Tracking & Spatiotemporal Multi-View Fusion."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from forestpersons.evaluation import EvaluationPrediction
from forestpersons.mr20b_tracking import (
    KalmanBoxTrack,
    TrackObservation,
    audit_tracking_zip,
    build_synthetic_tracking_benchmark_suite,
    compute_rx_anomaly_map,
    evaluate_mot_metrics,
    load_tracking_set_from_zip,
    make_1d_camera_array_rig,
    project_and_fuse_1d_array_frame,
    run_tracker_on_sequence,
    rx_map_to_detections,
)


def test_rx_anomaly_map_and_blob_extraction_detects_color_outlier() -> None:
    rng = np.random.default_rng(123)
    bg = np.clip(
        np.stack([
            rng.normal(75, 4, (96, 96)),
            rng.normal(95, 5, (96, 96)),
            rng.normal(55, 4, (96, 96)),
        ], axis=-1),
        0,
        255,
    ).astype(np.uint8)
    # Inject a bright red anomaly patch at (40..50, 30..40)
    bg[30:40, 40:50, 0] = 240
    bg[30:40, 40:50, 1] = 20
    bg[30:40, 40:50, 2] = 20

    rx = compute_rx_anomaly_map(bg)
    assert rx.shape == (96, 96)
    assert float(rx[35, 45]) > 40.0
    dets, stats = rx_map_to_detections(rx, image_id="syn_rx", chi2_threshold=16.27, min_area_px=16)
    assert len(dets) == 1
    assert stats["rx_num_components"] == 1
    bx1, by1, bx2, by2 = dets[0].box
    assert 38.0 <= bx1 <= 42.0 and 28.0 <= by1 <= 32.0
    assert 48.0 <= bx2 <= 52.0 and 38.0 <= by2 <= 42.0


def test_kalman_track_predict_update_and_occlusion_damping() -> None:
    tr = KalmanBoxTrack(track_id=1, box=[100.0, 100.0, 120.0, 130.0], confidence=0.8, frame_idx=0)
    for step in range(1, 5):
        tr.predict()
        tr.update([100.0 + 10.0 * step, 100.0, 120.0 + 10.0 * step, 130.0], confidence=0.85)
    assert tr.hits == 5
    assert tr.time_since_update == 0
    assert tr.x[2] > 6.0  # learned +X velocity

    # Predict through 2 missed frames and confirm velocity damps
    v0 = float(tr.x[2])
    tr.predict()
    tr.predict()
    assert tr.time_since_update == 2
    assert float(tr.x[2]) < v0


def test_observed_only_vs_predicted_separation_in_mot_metrics() -> None:
    # 4 frames, 1 GT moving smoothly; detector misses frame 2 so tracker emits predicted state on frame 2
    gt_per_frame = [
        [{"box": [100.0 + 5.0 * t, 100.0, 120.0 + 5.0 * t, 130.0], "track_id": 1, "is_moving": True, "visibility_frac": (0.0 if t == 2 else 1.0)}]
        for t in range(4)
    ]
    pred_per_frame = [
        [TrackObservation(0, "f0", 1, [100.0, 100.0, 120.0, 130.0], 0.9, True)],
        [TrackObservation(1, "f1", 1, [105.0, 100.0, 125.0, 130.0], 0.9, True)],
        [TrackObservation(2, "f2", 1, [110.0, 100.0, 130.0, 130.0], 0.76, False)],  # Kalman extrapolated!
        [TrackObservation(3, "f3", 1, [115.0, 100.0, 135.0, 130.0], 0.9, True)],
    ]

    m_obs = evaluate_mot_metrics(gt_per_frame=gt_per_frame, pred_per_frame=pred_per_frame, iou_threshold=0.25, include_predicted=False)
    m_all = evaluate_mot_metrics(gt_per_frame=gt_per_frame, pred_per_frame=pred_per_frame, iou_threshold=0.25, include_predicted=True)

    assert m_obs["TP"] == 3 and m_obs["FN"] == 1 and m_obs["FP"] == 0
    assert m_obs["Frag"] == 1 and m_obs["occlusion_events"] == 1 and m_obs["reacq_rate"] == 1.0
    assert m_all["TP"] == 4 and m_all["FN"] == 0 and m_all["MOTA"] == 1.0 and m_all["IDF1"] == 1.0 and m_all["HOTA"] == 1.0


def test_t6_appearance_tracker_resolves_crossing_id_switch_and_t3_recovers_low_conf() -> None:
    # Two targets cross at t=3 (nearly overlapping boxes); distinct orthogonal DINOv3-like embeddings!
    e1 = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e2 = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    img_ids = [f"f{t}" for t in range(7)]
    gt_per_frame = []
    dets_per_frame = []
    embs_per_frame = []
    for t in range(7):
        x1, y1 = 100.0 + 14.0 * t, 100.0 + 10.0 * t
        x2, y2 = 100.0 + 14.0 * t, 160.0 - 10.0 * t
        b1 = [x1, y1, x1 + 22.0, y1 + 32.0]
        b2 = [x2, y2, x2 + 22.0, y2 + 32.0]
        gt_per_frame.append([
            {"box": b1, "track_id": 1, "is_moving": True, "visibility_frac": 0.9},
            {"box": b2, "track_id": 2, "is_moving": True, "visibility_frac": 0.9},
        ])
        # At t=4, person 1 has low-confidence detection (0.30) to verify ByteTrack-style recovery!
        c1 = 0.30 if t == 4 else 0.85
        dets_per_frame.append([
            EvaluationPrediction(img_ids[t], b1, c1),
            EvaluationPrediction(img_ids[t], b2, 0.85),
        ])
        embs_per_frame.append([e1, e2])

    out_t2 = run_tracker_on_sequence(per_frame_dets=dets_per_frame, image_ids=img_ids, tracker_type="T2_iou_gated", high_thr=0.50, low_thr=0.15, min_hits=1)
    out_t3 = run_tracker_on_sequence(per_frame_dets=dets_per_frame, image_ids=img_ids, tracker_type="T3_bytetrack_inspired", high_thr=0.50, low_thr=0.15, min_hits=1)
    out_t6 = run_tracker_on_sequence(
        per_frame_dets=dets_per_frame,
        image_ids=img_ids,
        tracker_type="T6_dinov3_appearance",
        high_thr=0.50,
        low_thr=0.15,
        min_hits=1,
        per_frame_embeddings=embs_per_frame,
    )

    m_t2 = evaluate_mot_metrics(gt_per_frame=gt_per_frame, pred_per_frame=out_t2, iou_threshold=0.25, include_predicted=False)
    m_t3 = evaluate_mot_metrics(gt_per_frame=gt_per_frame, pred_per_frame=out_t3, iou_threshold=0.25, include_predicted=False)
    m_t6 = evaluate_mot_metrics(gt_per_frame=gt_per_frame, pred_per_frame=out_t6, iou_threshold=0.25, include_predicted=False)

    # T2 misses the low-conf detection at t=4; T3 and T6 recover it!
    assert m_t2["TP"] == 13
    assert m_t3["TP"] == 14
    assert m_t6["TP"] == 14 and m_t6["IDSW"] == 0 and m_t6["IDF1"] == 1.0


def test_1d_camera_array_projection_and_rescue_preserves_single_view_target() -> None:
    K, M_true, _ = make_1d_camera_array_rig(num_cameras=10, spacing_m=1.0, altitude_m=35.0, focal_px=640.0, img_size=512)
    ref_idx = 4
    ground_shift = 640.0 / 35.0
    # Target A seen in cameras 2, 4, 6; Target B seen ONLY in camera 4 with high conf 0.90 (rescue test)
    per_view = {ci: [] for ci in range(10)}
    for ci in (2, 4, 6):
        dx = -(ci - ref_idx) * ground_shift
        per_view[ci].append(EvaluationPrediction(f"c{ci}", [200.0 + dx, 200.0, 220.0 + dx, 232.0], 0.72))
    per_view[4].append(EvaluationPrediction("c4", [340.0, 120.0, 360.0, 152.0], 0.90))

    fused_strict = project_and_fuse_1d_array_frame(per_view, K=K, extrinsics_m3x4=M_true, ref_idx=ref_idx, altitude_m=35.0, image_id="f0", use_rescue=False)
    fused_rescue = project_and_fuse_1d_array_frame(per_view, K=K, extrinsics_m3x4=M_true, ref_idx=ref_idx, altitude_m=35.0, image_id="f0", use_rescue=True, rescue_conf=0.80)

    assert len(fused_strict) == 1  # Only Target A passes 2-view consensus
    assert len(fused_rescue) == 2  # Target B rescued!


def test_synthetic_benchmark_split_isolation_and_empty_scene_controls() -> None:
    suite = build_synthetic_tracking_benchmark_suite(seed=42)
    cal = [s for s in suite if s["split"] == "cal"]
    ev = [s for s in suite if s["split"] == "eval"]
    assert len(cal) == 4 and len(ev) == 4
    assert set(s["seq_id"] for s in cal).isdisjoint(set(s["seq_id"] for s in ev))
    assert any(not s["include_people"] for s in cal)
    assert any(not s["include_people"] for s in ev)
    # Verify non-empty sequence includes both moving and stationary GT targets
    non_empty = [s for s in ev if s["include_people"]][0]
    gts0 = non_empty["gt_per_frame"][0]
    assert any(g["is_moving"] for g in gts0) and any(not g["is_moving"] for g in gts0)


def test_audit_and_load_tracking_zip_roundtrip(tmp_path: Path) -> None:
    zp = tmp_path / "mini_data.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        for sname, val in [("SET1", 45), ("SET2", 130)]:
            arr = np.full((32, 32, 3), val, dtype=np.uint8)
            buf = io.BytesIO()
            Image.fromarray(arr).save(buf, format="PNG")
            raw = buf.getvalue()
            for ci in range(10):
                zf.writestr(f"data/{sname}/C{ci}.png", raw)
            zf.writestr(f"data/{sname}/Integral.png", raw)

    audit = audit_tracking_zip(zp)
    assert audit["crc_ok"] is True
    assert audit["num_sets"] == 2
    assert audit["total_images"] == 22
    assert audit["shaded_sets_count"] == 1 and audit["bright_sets_count"] == 1
    assert audit["has_videos"] is False and audit["has_person_or_track_annotations"] is False

    loaded = load_tracking_set_from_zip(zp, "SET1")
    assert len(loaded["cameras"]) == 10 and loaded["integral"].shape == (32, 32, 3)
