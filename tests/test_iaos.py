"""Unit and regression tests for MR-20A Inverse Airborne Optical Sectioning (IAOS)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from forestpersons.evaluation import EvaluationPrediction
from forestpersons.iaos import (
    build_synthetic_iaos_benchmark_suite,
    compute_roi_cnr,
    compute_temporal_independence_weights,
    estimate_motion_blind_window,
    estimate_motion_roi_variance_official,
    fuse_temporal_detections,
    generate_synthetic_iaos_sequence,
    iaos_integrate_window,
    motion_params_to_pixel_shift,
    pixel_shift_to_motion_params,
    radon_filter_image,
)


def test_iaos_motion_shift_roundtrip_and_radon_streak_suppression() -> None:
    for ang in (0.0, 28.0, 90.0, 135.0, 210.0, 315.0):
        dx, dy = motion_params_to_pixel_shift(ang, 0.85, fps=5.0, drone_height_m=35.0, fov_deg=36.0, resolution=512)
        ang2, spd2 = pixel_shift_to_motion_params(dx, dy, fps=5.0, drone_height_m=35.0, fov_deg=36.0, resolution=512)
        assert abs(((ang2 - ang + 180.0) % 360.0) - 180.0) < 1e-4
        assert abs(spd2 - 0.85) < 1e-4

    # Verify Radon streak filtering suppresses lines parallel to motion angle across quadrants
    size = 96
    yy, xx = np.mgrid[:size, :size].astype(np.float32)
    cx, cy = size / 2.0, size / 2.0
    for ang in (0.0, 45.0, 90.0, 135.0):
        # Create an elongated streak along `ang` + a compact circular target off-center
        rad = math.radians(ang)
        perp = abs(-(xx - cx) * math.sin(rad) + (yy - cy) * math.cos(rad))
        streak = 180.0 * np.exp(-0.5 * (perp / 2.0) ** 2)
        spot = 200.0 * np.exp(-0.5 * (((xx - 24.0) ** 2 + (yy - 72.0) ** 2) / 3.5 ** 2))
        img = np.clip(30.0 + streak + spot, 0.0, 255.0)

        filt = radon_filter_image(img, motion_angle_deg=ang, half_width_deg=12.0)
        assert filt.shape == img.shape
        # Ratio of compact spot contrast to streak peak must increase substantially after Radon filtering
        bg_med = float(np.median(img))
        raw_streak_peak = float(img[int(cy), int(cx)] - bg_med)
        raw_spot_peak = float(img[72, 24] - bg_med)
        f_med = float(np.median(filt))
        filt_streak_peak = max(float(filt[int(cy), int(cx)] - f_med), 1e-3)
        filt_spot_peak = float(filt[72, 24] - f_med)
        assert (filt_spot_peak / filt_streak_peak) > 1.8 * (raw_spot_peak / max(raw_streak_peak, 1e-3))


def test_iaos_motion_integration_and_estimators_on_synthetic_sequence() -> None:
    seq = generate_synthetic_iaos_sequence(
        seq_id="unit_test_linear",
        split="cal",
        num_frames=16,
        size=256,
        fps=5.0,
        occlusion_density=0.55,
        moving_speed_mps=1.0,
        moving_angle_deg=30.0,
        include_moving_person=True,
        include_stationary_person=True,
        seed=42,
    )
    frames = seq["frames"]
    oracle_shifts = seq["oracle_shifts_xy"]
    last_gt_moving = [g for g in seq["gt_per_frame"][-1] if g["is_moving"]][0]["box"]
    last_gt_stat = [g for g in seq["gt_per_frame"][-1] if not g["is_moving"]][0]["box"]

    # Motion-compensated IAOS sharpens moving target CNR relative to uncompensated averaging
    zero_shifts = [(0.0, 0.0)] * len(frames)
    avg_img = iaos_integrate_window(frames, zero_shifts, radon_mode="none")
    iaos_img = iaos_integrate_window(frames, oracle_shifts, radon_mode="none")
    cnr_avg_mov = compute_roi_cnr(avg_img, last_gt_moving)["cnr"]
    cnr_iaos_mov = compute_roi_cnr(iaos_img, last_gt_moving)["cnr"]
    assert cnr_iaos_mov > cnr_avg_mov + 1.0

    # Meanwhile IAOS smears the stationary target (lower CNR than uncompensated average!)
    cnr_avg_stat = compute_roi_cnr(avg_img, last_gt_stat)["cnr"]
    cnr_iaos_stat = compute_roi_cnr(iaos_img, last_gt_stat)["cnr"]
    assert cnr_iaos_stat < cnr_avg_stat

    # Blind deployable motion estimator recovers velocity close to true (dx, dy)
    est = estimate_motion_blind_window(
        frames, fps=5.0, drone_height_m=35.0, fov_deg=36.0, max_speed_mps=2.0, stabilize_camera=False, downsample=2
    )
    true_dx, true_dy = oracle_shifts[-1]
    assert est["is_moving"] is True
    assert math.hypot(est["dx_px"] - true_dx, est["dy_px"] - true_dy) < 1.2

    # Official ROI-seeded variance estimator tracks moving target without NaN/OOB
    init_roi = [g for g in seq["gt_per_frame"][0] if g["is_moving"]][0]["box"]
    roi_est = estimate_motion_roi_variance_official(frames[:8], init_roi, fps=5.0, max_eval=120)
    assert len(roi_est["shifts_xy"]) == 8
    assert all(np.isfinite(v) for v in roi_est["roi_variances"])


def test_iaos_temporal_fusion_independence_and_stationary_pathway() -> None:
    # 5 consecutive frames must have N_eff < 5 due to temporal correlation weighting
    w, n_eff, n_bins = compute_temporal_independence_weights([0, 1, 2, 3, 4], corr_scale_frames=2.0)
    assert len(w) == 5
    assert n_eff < 3.0
    assert n_bins == 3  # frames 0, 2, 4

    # Construct 8-frame window with:
    # - Moving target shifting (+8, 0) px/frame, detected in frames 1, 4, 7 (3 distinct temporal bins)
    # - Single-gap moving target detected ONLY in frame 3 at high conf 0.94
    # - Stationary target at [300, 300, 320, 330] detected in frames 0, 3, 7 at conf 0.85
    # - Transient single-frame FP in frame 2 at conf 0.60
    shifts = [(0.0, 0.0)] + [(8.0, 0.0)] * 7
    per_frame: list[list[EvaluationPrediction]] = [[] for _ in range(8)]
    for k in (1, 4, 7):
        x0 = 100.0 + 8.0 * k
        per_frame[k].append(EvaluationPrediction(f"f{k}", [x0, 100.0, x0 + 20.0, 130.0], 0.88))
    # Single-gap high-conf moving person at frame 3 -> aligns to x = 200 + 8*4 = 232 in frame 7
    per_frame[3].append(EvaluationPrediction("f3", [200.0, 200.0, 220.0, 230.0], 0.94))
    # Stationary person in frames 0, 3, 7
    for k in (0, 3, 7):
        per_frame[k].append(EvaluationPrediction(f"f{k}", [300.0, 300.0, 320.0, 330.0], 0.85))
    # Transient low-conf FP
    per_frame[2].append(EvaluationPrediction("f2", [40.0, 40.0, 60.0, 70.0], 0.60))

    strict, _ = fuse_temporal_detections(
        per_frame, shifts, image_id="f7", mode="strict_consensus", single_frame_rescue_conf=0.90
    )
    rescue, st_r = fuse_temporal_detections(
        per_frame, shifts, image_id="f7", mode="consensus_rescue", single_frame_rescue_conf=0.90
    )
    dual, st_d = fuse_temporal_detections(
        per_frame, shifts, image_id="f7", mode="consensus_rescue_dual", single_frame_rescue_conf=0.90
    )
    # Strict keeps ONLY the corroborated moving target (1 box); drops transient FP, single-gap, and stationary
    assert len(strict) == 1
    assert abs(strict[0].box[0] - 156.0) < 1.0
    # Rescue recovers the single-gap target too (2 boxes) while still suppressing transient FP
    assert len(rescue) == 2
    assert st_r["n_rescued"] == 1
    # Dual pathway recovers moving + single-gap + unshifted stationary target (3 boxes) while suppressing transient FP
    assert len(dual) == 3
    assert st_d["n_stationary_kept"] == 1
    assert any(abs(p.box[0] - 300.0) < 1e-3 for p in dual)


def test_synthetic_benchmark_split_isolation() -> None:
    suite = build_synthetic_iaos_benchmark_suite(seed=20261212)
    cal_ids = {s["seq_id"] for s in suite if s["split"] == "cal"}
    eval_ids = {s["seq_id"] for s in suite if s["split"] == "eval"}
    assert len(cal_ids) == 4 and len(eval_ids) == 4
    assert cal_ids.isdisjoint(eval_ids)
    # Both splits include an empty-scene background-motion control
    assert any((not s["include_moving_person"] and not s["include_stationary_person"]) for s in suite if s["split"] == "cal")
    assert any((not s["include_moving_person"] and not s["include_stationary_person"]) for s in suite if s["split"] == "eval")
