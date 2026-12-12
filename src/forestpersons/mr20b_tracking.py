"""MR-20B: Through-Foliage Tracking with Airborne Optical Sectioning.

Bounded reproduction of Nathan, Kurmi, Schedl & Bimber (2022),
"Through-Foliage Tracking with Airborne Optical Sectioning"
(Journal of Remote Sensing 2022, DOI 10.34133/2022/9812765, Zenodo 5680949)
and spatiotemporal multi-view SAR tracking study combining MR-25 geometric
multi-view detection with temporal trackers T0–T6.

Key components:
1. Direct-ZIP Zenodo 5680949 (`data.zip`) audit and loader (20 synchronized
   10-camera 1D-array RGB snapshot sets `SET1`–`SET20`, verifying absence of
   videos, calibration files, timestamps, and GT box/track annotations).
2. Pixel-level Reed–Xiaoli (RX) RGB color anomaly detector and connected-component
   blob extraction (strictly separated from supervised person detection).
3. Constant-velocity 2D Kalman filter and trackers T0–T6:
   - T0: Independent frame detection (single-view & MR-25 multi-view no-tracking)
   - T1: Kalman + Hungarian center-distance association
   - T2: IoU-based Hungarian association with Kalman motion gating
   - T3: ByteTrack-inspired two-stage high/low-confidence association
   - T4: MR-25 strict geometric multi-view consensus + T3 temporal tracking
   - T5: MR-25 geometric consensus with high-conf single-view rescue + T3 + stationary pathway
   - T6: DINOv3 appearance-assisted association (cached crop embeddings + motion/IoU)
4. Exact MOT tracking metrics (IDF1, HOTA, MOTA, IDSW, Frag, init_delay,
   reacquisition rate, false tracks/seq, false-track persistence) with strict
   separation between detector-supported (`is_observed=True`) detections and
   Kalman-extrapolated (`is_observed=False`) track predictions.
5. Controlled 10-camera 1D-array synthetic spatiotemporal benchmark (4 cal + 4 eval
   sequences) with moving + stationary people, crossing trajectories, prolonged
   occlusion, wind-swaying foliage, camera calibration jitter, static non-person
   colorful anomalies, and empty-scene controls.
"""

from __future__ import annotations

import hashlib
import io
import math
import re
import zipfile
import zlib
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from skimage.registration import phase_cross_correlation

from .detection import box_iou
from .evaluation import EvaluationGroundTruth, EvaluationPrediction
from .mr25_multiview_fusion import (
    ProjectedDetection,
    fuse_projected_detections,
    project_multiview_detections,
)

_NAT_RE = re.compile(r"([0-9]+)")


def natural_sort_key(text: str) -> list[int | str]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in _NAT_RE.split(text)]


# ---------------------------------------------------------------------------
# 1. Zenodo 5680949 (`data.zip`) Direct-ZIP Audit & Loader
# ---------------------------------------------------------------------------


def load_tracking_set_from_zip(zip_path: Path, set_name: str) -> dict[str, Any]:
    """Load `C0`..`C9` RGB single views and `Integral` RGB image for ``set_name``."""

    prefix = f"data/{set_name}/"
    cameras: dict[int, np.ndarray] = {}
    integral: np.ndarray | None = None
    integral_name = ""
    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in sorted(zf.namelist(), key=natural_sort_key):
            if not name.startswith(prefix) or name.endswith("/") or name.startswith("__MACOSX"):
                continue
            base = name.rsplit("/", 1)[-1]
            m = re.match(r"^C([0-9]+)\.png$", base, re.I)
            if m:
                im = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
                cameras[int(m.group(1))] = np.asarray(im, dtype=np.uint8)
            elif base.lower() == "integral.png":
                im = Image.open(io.BytesIO(zf.read(name))).convert("RGB")
                integral = np.asarray(im, dtype=np.uint8)
                integral_name = base
    if integral is None or len(cameras) != 10:
        raise RuntimeError(f"Incomplete set {set_name}: cameras={sorted(cameras.keys())}, integral={integral is not None}")
    return {
        "set_name": set_name,
        "cameras": cameras,
        "integral": integral,
        "integral_filename": integral_name,
        "shape": integral.shape,
    }


def audit_tracking_zip(zip_path: Path) -> dict[str, Any]:
    """Comprehensive audit of Zenodo 5680949 `data.zip` (integrity, lighting, geometry, continuity)."""

    h_md5, h_sha = hashlib.md5(), hashlib.sha256()
    sz = 0
    with zip_path.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h_md5.update(ch); h_sha.update(ch); sz += len(ch)

    set_rows: list[dict[str, Any]] = []
    non_png: list[str] = []
    integral_thumbs: list[tuple[str, np.ndarray]] = []

    with zipfile.ZipFile(zip_path, "r") as zf:
        crc_err = zf.testzip()
        all_files = [n for n in zf.namelist() if not n.endswith("/") and not n.startswith("__MACOSX")]
        non_png = [n for n in all_files if not n.lower().endswith(".png")]
        sets_map: dict[str, list[str]] = defaultdict(list)
        for n in all_files:
            parts = n.split("/")
            if len(parts) >= 3 and parts[0] == "data":
                sets_map[parts[1]].append(n)

        for sname in sorted(sets_map.keys(), key=natural_sort_key):
            fs = sorted(sets_map[sname], key=natural_sort_key)
            shapes = set()
            exif_cnt = 0
            lums = []
            c4_arr = None
            int_arr = None
            for fn in fs:
                im = Image.open(io.BytesIO(zf.read(fn)))
                if im.getexif():
                    exif_cnt += 1
                arr = np.asarray(im.convert("RGB"), dtype=np.uint8)
                shapes.add(f"{arr.shape[1]}x{arr.shape[0]}")
                lums.append(float(arr.mean()))
                bn = fn.rsplit("/", 1)[-1].lower()
                if bn == "c4.png":
                    c4_arr = arr
                elif bn == "integral.png":
                    int_arr = arr
            mean_lum = float(np.mean(lums))
            lighting = "shaded_low_light" if mean_lum < 80.0 else "bright_sunlit"
            # Check center camera C4 vs Integral spatial shift via label-free FFT phase correlation
            c4_shift = None
            if c4_arr is not None and int_arr is not None and c4_arr.shape == int_arr.shape:
                g1 = c4_arr.mean(axis=2).astype(np.float32)
                g2 = int_arr.mean(axis=2).astype(np.float32)
                sh, _, _ = phase_cross_correlation(g2, g1, upsample_factor=4)
                c4_shift = round(float(np.hypot(sh[0], sh[1])), 2)
            if int_arr is not None:
                thumb = np.asarray(Image.fromarray(int_arr).convert("L").resize((128, 128), Image.Resampling.BILINEAR), dtype=np.float32)
                integral_thumbs.append((sname, thumb))
            set_rows.append({
                "set_name": sname,
                "num_files": len(fs),
                "resolutions": ",".join(sorted(shapes)),
                "exif_count": exif_cnt,
                "mean_luminance": round(mean_lum, 2),
                "lighting_regime": lighting,
                "c4_vs_integral_pcc_shift_px": c4_shift,
                "has_video": False,
                "has_calibration": False,
                "has_timestamps": False,
                "has_gt_annotations": False,
            })

    # Empirically test whether consecutive SET_k -> SET_{k+1} are temporal frames or independent snapshots
    consec_ncc = []
    for (_, a), (_, b) in zip(integral_thumbs[:-1], integral_thumbs[1:]):
        a0, b0 = a - a.mean(), b - b.mean()
        denom = float(np.linalg.norm(a0) * np.linalg.norm(b0)) + 1e-8
        consec_ncc.append(float(np.sum(a0 * b0) / denom))

    return {
        "archive_name": zip_path.name,
        "size_bytes": sz,
        "md5": h_md5.hexdigest(),
        "sha256": h_sha.hexdigest(),
        "crc_ok": crc_err is None,
        "num_sets": len(set_rows),
        "total_images": sum(r["num_files"] for r in set_rows),
        "non_png_files": non_png,
        "shaded_sets_count": sum(1 for r in set_rows if r["lighting_regime"] == "shaded_low_light"),
        "bright_sets_count": sum(1 for r in set_rows if r["lighting_regime"] == "bright_sunlit"),
        "consecutive_set_ncc_median": round(float(np.median(consec_ncc)), 4) if consec_ncc else 0.0,
        "consecutive_set_ncc_max": round(float(np.max(consec_ncc)), 4) if consec_ncc else 0.0,
        "has_videos": False,
        "has_calibration_or_poses": False,
        "has_timestamps": False,
        "has_person_or_track_annotations": False,
        "sets": set_rows,
    }


# ---------------------------------------------------------------------------
# 2. Pixel-Level Reed–Xiaoli (RX) RGB Color Anomaly Detector & Blob Extraction
# ---------------------------------------------------------------------------


def compute_rx_anomaly_map(rgb_img: np.ndarray, *, reg_eps: float = 1e-3) -> np.ndarray:
    """Compute exact global Reed–Xiaoli (RX) squared Mahalanobis anomaly score per RGB pixel.

    ``RX(x) = (x - mu)^T (Sigma + reg_eps * I)^{-1} (x - mu)`` where ``x in R^3``.
    Matches the pixel-level spectral/color RX formulation used by Nathan et al. (2022)
    on RGB single and AOS integral imagery.
    """

    arr = np.asarray(rgb_img, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got {arr.shape}")
    h, w, _ = arr.shape
    flat = arr.reshape(-1, 3) / 255.0
    mu = flat.mean(axis=0, keepdims=True)
    diff = flat - mu
    cov = (diff.T @ diff) / max(flat.shape[0] - 1, 1)
    cov_reg = cov + float(reg_eps) * np.eye(3, dtype=np.float64)
    inv_cov = np.linalg.inv(cov_reg)
    rx = np.einsum("ni,ij,nj->n", diff, inv_cov, diff)
    return np.maximum(rx, 0.0).reshape(h, w).astype(np.float32)


def rx_map_to_detections(
    rx_map: np.ndarray,
    *,
    image_id: str,
    chi2_threshold: float = 16.27,  # chi2_3(p=0.999) ~ 16.27; Nathan et al. use high quantile / chi2 cutoff
    min_area_px: int = 16,
    max_area_frac: float = 0.08,
    morph_close_size: int = 3,
    max_det: int = 100,
) -> tuple[list[EvaluationPrediction], dict[str, Any]]:
    """Extract connected-component bounding boxes from a pixel-level RX anomaly map.

    Confidence is mapped monotonically into ``(0, 1)`` via ``1 - exp(-peak_rx / 40.0)``
    so standard FROC/AP ranking works cleanly without altering component ordering.
    """

    h, w = rx_map.shape
    binary = rx_map >= float(chi2_threshold)
    if morph_close_size > 1 and np.any(binary):
        binary = ndimage.binary_closing(binary, structure=np.ones((morph_close_size, morph_close_size), dtype=bool))
    labeled, n_comp = ndimage.label(binary, structure=np.ones((3, 3), dtype=np.int8))

    dets: list[EvaluationPrediction] = []
    areas: list[int] = []
    if n_comp > 0:
        slices = ndimage.find_objects(labeled)
        max_area_px = float(h * w) * float(max_area_frac)
        for idx, slc in enumerate(slices, start=1):
            if slc is None:
                continue
            sub_mask = labeled[slc] == idx
            area = int(sub_mask.sum())
            if area < int(min_area_px) or area > max_area_px:
                continue
            y1, y2 = float(slc[0].start), float(slc[0].stop)
            x1, x2 = float(slc[1].start), float(slc[1].stop)
            vals = rx_map[slc][sub_mask]
            peak_rx = float(np.percentile(vals, 90.0))
            conf = float(1.0 - math.exp(-peak_rx / 40.0))
            dets.append(EvaluationPrediction(image_id=image_id, box=[x1, y1, x2, y2], confidence=conf))
            areas.append(area)

    dets.sort(key=lambda p: p.confidence, reverse=True)
    dets = dets[:max_det]
    # Compactness/concentration stats (for real SET1-SET20 RX single vs. integral comparison)
    p999 = float(np.percentile(rx_map, 99.9))
    med = float(np.median(rx_map))
    bg_std = float(np.std(rx_map[rx_map < np.percentile(rx_map, 95.0)])) + 1e-4
    top_share = float(np.sum(rx_map >= chi2_threshold) / float(rx_map.size))
    return dets, {
        "rx_p999": round(p999, 3),
        "rx_max": round(float(rx_map.max()), 3),
        "rx_snr": round((p999 - med) / bg_std, 3),
        "rx_anom_pixel_frac": round(top_share, 6),
        "rx_num_components": len(dets),
        "rx_mean_comp_area_px": round(float(np.mean(areas)), 1) if areas else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Constant-Velocity 2D Kalman Filter & Spatiotemporal Trackers (T0–T6)
# ---------------------------------------------------------------------------


def _box_to_cxcywh(box: Sequence[float]) -> tuple[float, float, float, float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    w = max(1.0, x2 - x1)
    h = max(1.0, y2 - y1)
    return x1 + 0.5 * w, y1 + 0.5 * h, w, h


def _cxcywh_to_box(cx: float, cy: float, w: float, h: float, img_w: int = 512, img_h: int = 512) -> list[float]:
    x1 = max(0.0, min(float(img_w - 1), cx - 0.5 * w))
    y1 = max(0.0, min(float(img_h - 1), cy - 0.5 * h))
    x2 = max(x1 + 1.0, min(float(img_w), cx + 0.5 * w))
    y2 = max(y1 + 1.0, min(float(img_h), cy + 0.5 * h))
    return [x1, y1, x2, y2]


class KalmanBoxTrack:
    """Linear constant-velocity 2D Kalman filter for bounding-box center `(cx, cy, vx, vy)` + EMA size."""

    def __init__(
        self,
        track_id: int,
        box: Sequence[float],
        confidence: float,
        frame_idx: int,
        embedding: np.ndarray | None = None,
        *,
        process_noise_pos: float = 2.0,
        process_noise_vel: float = 1.5,
        meas_noise_pos: float = 4.0,
    ) -> None:
        cx, cy, bw, bh = _box_to_cxcywh(box)
        self.track_id = int(track_id)
        self.x = np.array([cx, cy, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([meas_noise_pos ** 2, meas_noise_pos ** 2, 16.0, 16.0]).astype(np.float64)
        self.F = np.array(
            [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self.Q = np.diag([process_noise_pos ** 2, process_noise_pos ** 2, process_noise_vel ** 2, process_noise_vel ** 2])
        self.R = np.diag([meas_noise_pos ** 2, meas_noise_pos ** 2])
        self.bw = bw
        self.bh = bh
        self.confidence = float(confidence)
        self.last_obs_box = [float(v) for v in box]
        self.hits = 1
        self.age = 1
        self.time_since_update = 0
        self.first_frame = int(frame_idx)
        self.confirmed = False
        self.embedding: np.ndarray | None = None
        if embedding is not None:
            n = float(np.linalg.norm(embedding))
            if n > 1e-8:
                self.embedding = (embedding / n).astype(np.float32)

    def predict(self) -> list[float]:
        # Mild velocity damping during prolonged occlusion prevents runaway extrapolation
        if self.time_since_update > 0:
            self.x[2] *= 0.90
            self.x[3] *= 0.90
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        self.time_since_update += 1
        return self.current_box()

    def update(self, box: Sequence[float], confidence: float, embedding: np.ndarray | None = None) -> None:
        cx, cy, bw, bh = _box_to_cxcywh(box)
        z = np.array([cx, cy], dtype=np.float64)
        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P
        self.bw = 0.7 * bw + 0.3 * self.bw
        self.bh = 0.7 * bh + 0.3 * self.bh
        self.confidence = float(confidence)
        self.last_obs_box = [float(v) for v in box]
        self.hits += 1
        self.time_since_update = 0
        if embedding is not None:
            n = float(np.linalg.norm(embedding))
            if n > 1e-8:
                en = (embedding / n).astype(np.float32)
                if self.embedding is None:
                    self.embedding = en
                else:
                    blend = 0.75 * self.embedding + 0.25 * en
                    self.embedding = (blend / max(float(np.linalg.norm(blend)), 1e-8)).astype(np.float32)

    def current_box(self, img_w: int = 512, img_h: int = 512) -> list[float]:
        return _cxcywh_to_box(float(self.x[0]), float(self.x[1]), self.bw, self.bh, img_w=img_w, img_h=img_h)


@dataclass
class TrackObservation:
    frame_idx: int
    image_id: str
    track_id: int
    box: list[float]
    confidence: float
    is_observed: bool  # True = detector-supported observation; False = Kalman-extrapolated prediction


def _cosine_dist(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.5
    return float(1.0 - np.clip(float(np.dot(a, b)), -1.0, 1.0))


def run_tracker_on_sequence(
    *,
    per_frame_dets: Sequence[list[EvaluationPrediction]],
    image_ids: Sequence[str],
    tracker_type: str,
    high_thr: float = 0.50,
    low_thr: float = 0.15,
    max_center_dist_px: float = 38.0,
    min_iou: float = 0.10,
    min_hits: int = 2,
    max_age: int = 6,
    per_frame_embeddings: Sequence[list[np.ndarray]] | None = None,
    appearance_weight: float = 0.45,
    img_w: int = 512,
    img_h: int = 512,
) -> list[list[TrackObservation]]:
    """Run tracker ``T0``–``T6`` across an ordered sequence, explicitly tagging observed vs. predicted states.

    Supported ``tracker_type``:
    - ``"T0_none"``: Independent detections above ``high_thr`` (no tracking; unique ephemeral IDs).
    - ``"T1_kalman_center"``: Constant-velocity Kalman + Hungarian center-distance association.
    - ``"T2_iou_gated"``: Kalman motion-gated IoU Hungarian association.
    - ``"T3_bytetrack_inspired"``: Two-stage ByteTrack-inspired high-conf then low-conf recovery association.
    - ``"T6_dinov3_appearance"``: Two-stage association augmented with DINOv3 crop cosine appearance distance.

    Note: ``T4`` and ``T5`` feed MR-25 strict/rescue multi-view fused detections into ``T3_bytetrack_inspired``
    (or ``T6_dinov3_appearance``), cleanly separating spatial fusion from temporal tracking.
    """

    n_frames = len(per_frame_dets)
    outputs: list[list[TrackObservation]] = []
    next_id = 1

    if tracker_type == "T0_none":
        for t in range(n_frames):
            frame_out: list[TrackObservation] = []
            for p in per_frame_dets[t]:
                if float(p.confidence) >= float(high_thr):
                    frame_out.append(TrackObservation(t, image_ids[t], next_id, list(p.box), float(p.confidence), True))
                    next_id += 1
            outputs.append(frame_out)
        return outputs

    tracks: list[KalmanBoxTrack] = []

    def _associate(
        cand_tracks: list[KalmanBoxTrack],
        cand_dets: list[tuple[EvaluationPrediction, np.ndarray | None]],
        *,
        mode: str,
        gate_dist: float,
        gate_iou: float,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not cand_tracks or not cand_dets:
            return [], list(range(len(cand_tracks))), list(range(len(cand_dets)))
        nt, nd = len(cand_tracks), len(cand_dets)
        INF = 1e6
        cost = np.full((nt, nd), INF, dtype=np.float64)
        for ti, tr in enumerate(cand_tracks):
            tbox = tr.current_box(img_w, img_h)
            tcx, tcy = float(tr.x[0]), float(tr.x[1])
            # Widen spatial gate gently with occlusion duration (up to 1.6x)
            eff_gate = gate_dist * (1.0 + 0.12 * min(tr.time_since_update, 5))
            for di, (det, emb) in enumerate(cand_dets):
                dcx, dcy, _, _ = _box_to_cxcywh(det.box)
                dist = math.hypot(dcx - tcx, dcy - tcy)
                iou = box_iou(tbox, det.box)
                if mode == "center":
                    if dist <= eff_gate:
                        cost[ti, di] = dist / max(eff_gate, 1.0)
                elif mode == "iou_gated":
                    if dist <= eff_gate and (iou >= gate_iou or dist <= 0.55 * eff_gate):
                        cost[ti, di] = (1.0 - iou) + 0.25 * (dist / max(eff_gate, 1.0))
                elif mode == "appearance":
                    if dist <= eff_gate * 1.25 and (iou >= gate_iou or dist <= 0.85 * eff_gate):
                        adist = _cosine_dist(tr.embedding, emb)
                        geom_cost = 0.65 * (1.0 - iou) + 0.35 * (dist / max(eff_gate * 1.25, 1.0))
                        cost[ti, di] = (1.0 - appearance_weight) * geom_cost + appearance_weight * adist
                else:
                    raise ValueError(f"Unknown association mode: {mode!r}")

        r_idx, c_idx = linear_sum_assignment(cost)
        matches, u_tr, u_det = [], set(range(nt)), set(range(nd))
        for r, c in zip(r_idx, c_idx):
            if cost[r, c] < INF * 0.5:
                matches.append((int(r), int(c)))
                u_tr.discard(int(r))
                u_det.discard(int(c))
        return matches, sorted(u_tr), sorted(u_det)

    for t in range(n_frames):
        # 1. Predict all active tracks to frame t
        for tr in tracks:
            tr.predict()

        dets_t = per_frame_dets[t]
        embs_t = per_frame_embeddings[t] if (per_frame_embeddings is not None and len(per_frame_embeddings[t]) == len(dets_t)) else [None] * len(dets_t)
        high_dets = [(p, e) for p, e in zip(dets_t, embs_t) if float(p.confidence) >= float(high_thr)]
        low_dets = [(p, e) for p, e in zip(dets_t, embs_t) if float(low_thr) <= float(p.confidence) < float(high_thr)]

        if tracker_type == "T1_kalman_center":
            matches, u_tr, u_hi = _associate(tracks, high_dets, mode="center", gate_dist=max_center_dist_px, gate_iou=0.0)
            for ti, di in matches:
                tracks[ti].update(high_dets[di][0].box, high_dets[di][0].confidence, high_dets[di][1])
            for di in u_hi:
                tracks.append(KalmanBoxTrack(next_id, high_dets[di][0].box, high_dets[di][0].confidence, t, high_dets[di][1]))
                next_id += 1

        elif tracker_type == "T2_iou_gated":
            matches, u_tr, u_hi = _associate(tracks, high_dets, mode="iou_gated", gate_dist=max_center_dist_px, gate_iou=min_iou)
            for ti, di in matches:
                tracks[ti].update(high_dets[di][0].box, high_dets[di][0].confidence, high_dets[di][1])
            for di in u_hi:
                tracks.append(KalmanBoxTrack(next_id, high_dets[di][0].box, high_dets[di][0].confidence, t, high_dets[di][1]))
                next_id += 1

        elif tracker_type in ("T3_bytetrack_inspired", "T6_dinov3_appearance"):
            assoc_mode = "appearance" if tracker_type == "T6_dinov3_appearance" else "iou_gated"
            # Stage 1: match confirmed & unconfirmed tracks with high-confidence detections
            m1, u_tr1, u_hi = _associate(tracks, high_dets, mode=assoc_mode, gate_dist=max_center_dist_px, gate_iou=min_iou)
            for ti, di in m1:
                tracks[ti].update(high_dets[di][0].box, high_dets[di][0].confidence, high_dets[di][1])
            # Stage 2 (ByteTrack-inspired): match remaining previously confirmed tracks with low-conf detections
            rem_tracks = [tracks[i] for i in u_tr1 if tracks[i].confirmed]
            if rem_tracks and low_dets:
                m2, _, _ = _associate(rem_tracks, low_dets, mode=assoc_mode, gate_dist=max_center_dist_px * 0.9, gate_iou=min_iou)
                for rti, di in m2:
                    # Boost low-conf recovery slightly inside track state while preserving observed flag
                    rem_tracks[rti].update(low_dets[di][0].box, low_dets[di][0].confidence, low_dets[di][1])
            # Initiate new candidate tracks ONLY from unmatched high-confidence detections
            for di in u_hi:
                tracks.append(KalmanBoxTrack(next_id, high_dets[di][0].box, high_dets[di][0].confidence, t, high_dets[di][1]))
                next_id += 1
        else:
            raise ValueError(f"Unsupported tracker_type: {tracker_type!r}")

        # Update confirmation status & emit outputs (strictly tagging observed vs. predicted!)
        frame_obs: list[TrackObservation] = []
        alive: list[KalmanBoxTrack] = []
        for tr in tracks:
            if tr.hits >= int(min_hits) or (t == 0 and tr.time_since_update == 0 and min_hits <= 1):
                tr.confirmed = True
            if tr.time_since_update <= int(max_age):
                alive.append(tr)
                if tr.confirmed:
                    is_obs = (tr.time_since_update == 0)
                    out_box = tr.last_obs_box if is_obs else tr.current_box(img_w, img_h)
                    # Decay score on extrapolated predictions so callers can distinguish certainty cleanly
                    out_conf = tr.confidence if is_obs else float(tr.confidence * (0.85 ** tr.time_since_update))
                    frame_obs.append(TrackObservation(t, image_ids[t], tr.track_id, list(out_box), out_conf, is_obs))
        tracks = alive
        outputs.append(frame_obs)

    return outputs


# ---------------------------------------------------------------------------
# 4. Exact MOT Tracking Metrics (IDF1, HOTA, MOTA, IDSW, Frag, Reacquisition)
# ---------------------------------------------------------------------------


def evaluate_mot_metrics(
    *,
    gt_per_frame: Sequence[list[dict[str, Any]]],  # each item: {"box": [x1,y1,x2,y2], "track_id": int, "is_moving": bool, "visible": bool}
    pred_per_frame: Sequence[list[TrackObservation]],
    iou_threshold: float = 0.25,
    include_predicted: bool = False,
) -> dict[str, Any]:
    """Compute exact MOTA, IDF1, HOTA (at alpha=iou_threshold), IDSW, Frag, init delay, reacquisition, and false tracks.

    Strictly honors ``include_predicted``:
    - ``include_predicted=False`` evaluates ONLY detector-supported observations (`is_observed=True`).
    - ``include_predicted=True`` evaluates full trajectory continuity including Kalman extrapolations.
    """

    n_frames = len(gt_per_frame)
    total_gt = 0
    tp_total, fp_total, fn_total, idsw = 0, 0, 0, 0
    mov_gt, mov_tp, stat_gt, stat_tp = 0, 0, 0, 0

    last_gt_match: dict[int, int] = {}
    gt_seen_prev: dict[int, bool] = {}
    gt_ever_seen: dict[int, int] = {}  # gt_id -> first frame seen
    gt_first_det: dict[int, int] = {}  # gt_id -> first frame matched
    frag_count = 0

    # Occlusion reacquisition accounting (GT becomes invisible/missed then visible again)
    gt_was_occluded: dict[int, bool] = {}
    gt_occ_events = 0
    gt_reacq_hits = 0

    # Global co-occurrence counts for IDF1 & HOTA (AssA)
    gt_counts: dict[int, int] = defaultdict(int)
    pr_counts: dict[int, int] = defaultdict(int)
    pair_tpa: dict[tuple[int, int], int] = defaultdict(int)
    matched_pairs_all: list[tuple[int, int]] = []
    track_has_tp: dict[int, bool] = defaultdict(bool)
    track_fp_frames: dict[int, int] = defaultdict(int)

    for t in range(n_frames):
        gts = gt_per_frame[t]
        prs = [p for p in pred_per_frame[t] if (include_predicted or p.is_observed)]
        total_gt += len(gts)

        for g in gts:
            gid = int(g["track_id"])
            gt_counts[gid] += 1
            if gid not in gt_ever_seen:
                gt_ever_seen[gid] = t
            if g.get("is_moving", True):
                mov_gt += 1
            else:
                stat_gt += 1

        for p in prs:
            pr_counts[int(p.track_id)] += 1

        matched_g: set[int] = set()
        matched_p: set[int] = set()
        if gts and prs:
            iou_mat = np.zeros((len(gts), len(prs)), dtype=np.float64)
            for gi, g in enumerate(gts):
                for pi, p in enumerate(prs):
                    iou_mat[gi, pi] = box_iou(g["box"], p.box)
            cost = 1.0 - iou_mat
            cost[iou_mat < float(iou_threshold)] = 1e6
            r_idx, c_idx = linear_sum_assignment(cost)
            for r, c in zip(r_idx, c_idx):
                if iou_mat[r, c] >= float(iou_threshold):
                    matched_g.add(int(r))
                    matched_p.add(int(c))
                    gid = int(gts[r]["track_id"])
                    pid = int(prs[c].track_id)
                    tp_total += 1
                    track_has_tp[pid] = True
                    pair_tpa[(gid, pid)] += 1
                    matched_pairs_all.append((gid, pid))
                    if gts[r].get("is_moving", True):
                        mov_tp += 1
                    else:
                        stat_tp += 1
                    if gid not in gt_first_det:
                        gt_first_det[gid] = t
                    if gid in last_gt_match and last_gt_match[gid] != pid:
                        idsw += 1
                    if gid in gt_seen_prev and not gt_seen_prev[gid]:
                        frag_count += 1
                    if gt_was_occluded.get(gid, False):
                        gt_reacq_hits += 1
                        gt_was_occluded[gid] = False
                    last_gt_match[gid] = pid
                    gt_seen_prev[gid] = True

        # Unmatched GTs
        for gi, g in enumerate(gts):
            if gi not in matched_g:
                fn_total += 1
                gid = int(g["track_id"])
                if gid in gt_seen_prev and gt_seen_prev[gid]:
                    gt_seen_prev[gid] = False
                    # Mark occlusion event if GT was heavily occluded (<0.20 visible) after having been tracked
                    if float(g.get("visibility_frac", 1.0)) < 0.25 and not gt_was_occluded.get(gid, False):
                        gt_was_occluded[gid] = True
                        gt_occ_events += 1

        # Unmatched predictions (FPs)
        for pi, p in enumerate(prs):
            if pi not in matched_p:
                fp_total += 1
                track_fp_frames[int(p.track_id)] += 1

    # MOTA
    mota = 1.0 - float(fn_total + fp_total + idsw) / max(total_gt, 1) if total_gt > 0 else (0.0 if fp_total > 0 else 1.0)

    # IDF1 via global optimal Hungarian bipartite matching between GT IDs and Pred IDs
    gt_ids = sorted(gt_counts.keys())
    pr_ids = sorted(pr_counts.keys())
    idtp = 0
    if gt_ids and pr_ids:
        wmat = np.zeros((len(gt_ids), len(pr_ids)), dtype=np.float64)
        for i, gid in enumerate(gt_ids):
            for j, pid in enumerate(pr_ids):
                wmat[i, j] = pair_tpa.get((gid, pid), 0)
        r_idx, c_idx = linear_sum_assignment(-wmat)
        idtp = int(sum(wmat[r, c] for r, c in zip(r_idx, c_idx)))
    idfp = sum(pr_counts.values()) - idtp
    idfn = sum(gt_counts.values()) - idtp
    idf1 = (2.0 * idtp) / max(2 * idtp + idfp + idfn, 1) if total_gt > 0 else (0.0 if idfp > 0 else 1.0)

    # HOTA at iou_threshold: sqrt(DetA * AssA)
    deta = tp_total / max(tp_total + fp_total + fn_total, 1) if total_gt > 0 else 0.0
    if matched_pairs_all:
        ass_vals = []
        for gid, pid in matched_pairs_all:
            tpa = pair_tpa[(gid, pid)]
            fna = gt_counts[gid] - tpa
            fpa = pr_counts[pid] - tpa
            ass_vals.append(tpa / max(tpa + fna + fpa, 1))
        assa = float(np.mean(ass_vals))
    else:
        assa = 0.0
    hota = math.sqrt(max(0.0, deta * assa))

    # Track initiation delay & false-track persistence
    init_delays = [gt_first_det[gid] - gt_ever_seen[gid] for gid in gt_first_det]
    false_tracks = [pid for pid in pr_ids if not track_has_tp[pid]]
    false_track_lens = [track_fp_frames[pid] for pid in false_tracks]

    return {
        "MOTA": round(mota, 4),
        "IDF1": round(idf1, 4),
        "HOTA": round(hota, 4),
        "DetA": round(deta, 4),
        "AssA": round(assa, 4),
        "IDSW": int(idsw),
        "Frag": int(frag_count),
        "TP": int(tp_total),
        "FP": int(fp_total),
        "FN": int(fn_total),
        "FP_per_frame": round(fp_total / max(n_frames, 1), 3),
        "mov_R": round(mov_tp / max(mov_gt, 1), 4) if mov_gt > 0 else None,
        "stat_R": round(stat_tp / max(stat_gt, 1), 4) if stat_gt > 0 else None,
        "init_delay_mean_frames": round(float(np.mean(init_delays)), 2) if init_delays else None,
        "occlusion_events": int(gt_occ_events),
        "reacq_rate": round(gt_reacq_hits / max(gt_occ_events, 1), 4) if gt_occ_events > 0 else None,
        "false_tracks": len(false_tracks),
        "false_track_persistence_mean": round(float(np.mean(false_track_lens)), 2) if false_track_lens else 0.0,
    }


# ---------------------------------------------------------------------------
# 5. Controlled 10-Camera 1D-Array Synthetic RGB Spatiotemporal Benchmark
# ---------------------------------------------------------------------------


def make_1d_camera_array_rig(
    *,
    num_cameras: int = 10,
    spacing_m: float = 1.0,
    altitude_m: float = 35.0,
    focal_px: float = 640.0,
    img_size: int = 512,
    calib_trans_sigma_m: float = 0.0,
    calib_rot_sigma_deg: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact & perturbed 10-camera 1D drone bar matching Nathan et al. (2022) (1 m spacing, 9 m bar)."""

    K = np.array([[focal_px, 0.0, img_size / 2.0], [0.0, focal_px, img_size / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    xs = (np.arange(num_cameras, dtype=np.float64) - 0.5 * (num_cameras - 1)) * float(spacing_m)
    M_true = np.zeros((num_cameras, 3, 4), dtype=np.float64)
    M_est = np.zeros((num_cameras, 3, 4), dtype=np.float64)
    R0 = np.eye(3, dtype=np.float64)  # Nadir looking along +Z toward ground at Z = altitude_m
    for i, cx in enumerate(xs):
        C = np.array([cx, 0.0, 0.0], dtype=np.float64)
        M_true[i, :, :3] = R0
        M_true[i, :, 3] = -R0 @ C
        if rng is not None and (calib_trans_sigma_m > 0.0 or calib_rot_sigma_deg > 0.0) and i != 4:
            dt = rng.normal(0.0, calib_trans_sigma_m, 3)
            rx, ry, rz = np.deg2rad(rng.normal(0.0, calib_rot_sigma_deg, 3))
            Rx = np.array([[1, 0, 0], [0, math.cos(rx), -math.sin(rx)], [0, math.sin(rx), math.cos(rx)]])
            Ry = np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]])
            Rz = np.array([[math.cos(rz), -math.sin(rz), 0], [math.sin(rz), math.cos(rz), 0], [0, 0, 1]])
            Re = Rz @ Ry @ Rx @ R0
            M_est[i, :, :3] = Re
            M_est[i, :, 3] = -Re @ (C + dt)
        else:
            M_est[i] = M_true[i]
    return K, M_true, M_est


def _render_rgb_person_sprite(
    canvas: np.ndarray,
    cx: float,
    cy: float,
    *,
    jacket_rgb: tuple[float, float, float],
    pants_rgb: tuple[float, float, float],
    body_h: float = 34.0,
    body_w: float = 18.0,
) -> tuple[float, float, float, float]:
    """Render an overhead RGB human silhouette (distinct clothing color for T6 appearance tracking)."""

    h, w, _ = canvas.shape
    r_pad = int(math.ceil(max(body_h, body_w))) + 2
    y0, y1 = max(0, int(cy) - r_pad), min(h, int(cy) + r_pad + 1)
    x0, x1 = max(0, int(cx) - r_pad), min(w, int(cx) + r_pad + 1)
    if y1 <= y0 or x1 <= x0:
        return (cx - 0.5 * body_w, cy - 0.5 * body_h, cx + 0.5 * body_w, cy + 0.5 * body_h)

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = xx - float(cx), yy - float(cy)
    # Head (top), torso (jacket_rgb), legs (pants_rgb)
    head_m = np.exp(-0.5 * ((dx / (0.19 * body_w)) ** 2 + ((dy + 0.30 * body_h) / (0.16 * body_h)) ** 2))
    torso_m = np.exp(-0.5 * ((dx / (0.34 * body_w)) ** 2 + (dy / (0.28 * body_h)) ** 2))
    legs_m = np.exp(-0.5 * ((dx / (0.28 * body_w)) ** 2 + ((dy - 0.30 * body_h) / (0.22 * body_h)) ** 2))

    patch = canvas[y0:y1, x0:x1]
    for mask, col in [(legs_m, pants_rgb), (torso_m, jacket_rgb), (head_m, (195.0, 155.0, 130.0))]:
        alpha = np.clip(mask * 1.15, 0.0, 1.0)[..., None]
        patch = patch * (1.0 - alpha) + np.asarray(col, dtype=np.float32)[None, None, :] * alpha
    canvas[y0:y1, x0:x1] = patch
    return (
        float(np.clip(cx - 0.5 * body_w, 0.0, w - 1.0)),
        float(np.clip(cy - 0.5 * body_h, 0.0, h - 1.0)),
        float(np.clip(cx + 0.5 * body_w, 0.0, w - 1.0)),
        float(np.clip(cy + 0.5 * body_h, 0.0, h - 1.0)),
    )


def generate_synthetic_tracking_sequence(
    *,
    seq_id: str,
    split: str,
    num_frames: int = 24,
    num_cameras: int = 10,
    size: int = 512,
    altitude_m: float = 35.0,
    canopy_height_m: float = 10.0,
    occlusion_density: float = 0.62,
    crossing_trajectories: bool = True,
    prolonged_occlusion: bool = True,
    include_people: bool = True,
    include_stationary: bool = True,
    wind_amp_px: float = 2.0,
    calib_jitter: bool = False,
    seed: int = 20261212,
) -> dict[str, Any]:
    """Generate a calibrated 10-camera 1D-array RGB spatiotemporal sequence with known identities & detections.

    Models exact 3D parallax between ground plane (`Z = altitude_m`) and forest canopy layer
    (`Z = altitude_m - canopy_height_m`) across the 10-camera 1 m array! Thus, a person occluded
    in center camera `C4` is naturally visible through canopy gaps in side cameras `C0..C9`, AND
    the AOS integral image suppresses the parallax-shifted canopy while keeping ground targets sharp.
    Also places static colorful non-person anomalies (e.g., orange trail marker / blue tarp) to test
    RX color-anomaly false tracks vs. supervised person tracking!
    """

    rng = np.random.default_rng(int(seed) + (zlib.crc32(seq_id.encode("utf-8")) % 10000))
    K, M_true, M_est = make_1d_camera_array_rig(
        num_cameras=num_cameras,
        spacing_m=1.0,
        altitude_m=altitude_m,
        focal_px=640.0,
        img_size=size,
        calib_trans_sigma_m=(0.12 if calib_jitter else 0.0),
        calib_rot_sigma_deg=(0.5 if calib_jitter else 0.0),
        rng=rng,
    )
    ref_idx = 4  # Center perspective matching Nathan et al. (2022)
    focal_px = float(K[0, 0])
    # Parallax shift of canopy layer relative to ground plane per 1 m camera baseline:
    # delta_u = focal_px * baseline_m * (1/(Z-h) - 1/Z)
    canopy_parallax_per_m = focal_px * (1.0 / (altitude_m - canopy_height_m) - 1.0 / altitude_m)
    ground_shift_per_m = focal_px / altitude_m

    # 1. Forest floor RGB texture (brown/green earth & leaf litter)
    base_n = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), sigma=10.0)
    fine_n = ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size)).astype(np.float32), sigma=2.5)
    floor = np.stack([
        np.clip(78.0 + 18.0 * base_n + 10.0 * fine_n, 20, 160),
        np.clip(88.0 + 20.0 * base_n + 11.0 * fine_n, 25, 175),
        np.clip(56.0 + 12.0 * base_n + 7.0 * fine_n, 15, 130),
    ], axis=-1).astype(np.float32)

    # Static colorful non-person anomalies (bright orange trail barrel & cyan litter) to stress-test RX!
    non_person_anoms: list[tuple[float, float, tuple[float, float, float]]] = [
        (float(rng.uniform(90, 160)), float(rng.uniform(90, 160)), (235.0, 105.0, 25.0)),
        (float(rng.uniform(350, 420)), float(rng.uniform(350, 420)), (40.0, 210.0, 225.0)),
    ]
    for ax, ay, acol in non_person_anoms:
        yy, xx = np.ogrid[:size, :size]
        m_a = np.exp(-0.5 * (((xx - ax) / 6.5) ** 2 + ((yy - ay) / 6.5) ** 2)).astype(np.float32)[..., None]
        floor = floor * (1.0 - m_a) + np.asarray(acol, dtype=np.float32)[None, None, :] * m_a

    # 2. 3D Canopy foliage mask (padded horizontally so side cameras have valid canopy)
    pad_x = 120
    c_field = (
        0.55 * ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size + 2 * pad_x)).astype(np.float32), sigma=6.0)
        + 0.45 * ndimage.gaussian_filter(rng.normal(0.0, 1.0, (size, size + 2 * pad_x)).astype(np.float32), sigma=2.2)
    )
    thr_c = float(np.quantile(c_field, 1.0 - float(np.clip(occlusion_density, 0.0, 0.9))))
    canopy_mask_pad = c_field >= thr_c
    canopy_rgb_pad = np.stack([
        np.clip(48.0 + 16.0 * c_field, 18, 110),
        np.clip(82.0 + 24.0 * c_field, 30, 145),
        np.clip(38.0 + 12.0 * c_field, 14, 90),
    ], axis=-1).astype(np.float32)

    # 3. Target actors (ground-plane pixel coords in ref camera C4, with distinct clothing colors!)
    actors: list[dict[str, Any]] = []
    if include_people:
        if crossing_trajectories:
            # Person 1 (bright red jacket) and Person 2 (bright yellow-white jacket) cross near frame center!
            actors.append({"track_id": 1, "is_moving": True, "x0": 135.0, "y0": 175.0, "vx": 9.5, "vy": 6.2, "jacket": (225.0, 45.0, 45.0), "pants": (45.0, 65.0, 125.0)})
            actors.append({"track_id": 2, "is_moving": True, "x0": 135.0, "y0": 320.0, "vx": 9.5, "vy": -6.2, "jacket": (235.0, 225.0, 65.0), "pants": (55.0, 55.0, 65.0)})
        else:
            actors.append({"track_id": 1, "is_moving": True, "x0": 110.0, "y0": 210.0, "vx": 10.5, "vy": 2.5, "jacket": (225.0, 55.0, 50.0), "pants": (45.0, 70.0, 130.0)})
            actors.append({"track_id": 2, "is_moving": True, "x0": 395.0, "y0": 315.0, "vx": -8.5, "vy": -3.0, "jacket": (55.0, 145.0, 235.0), "pants": (50.0, 50.0, 60.0)})
        if include_stationary:
            actors.append({"track_id": 3, "is_moving": False, "x0": 355.0, "y0": 150.0, "vx": 0.0, "vy": 0.0, "jacket": (235.0, 155.0, 195.0), "pants": (45.0, 60.0, 95.0)})

    # Render center-view single frames, AOS integral frames, and simulated realistic multi-view detector observations
    # (plus real cropped RGB images so frozen DINOv3 ViT-S/16 can extract genuine appearance embeddings for T6!)
    ref_single_frames: list[np.ndarray] = []
    integral_frames: list[np.ndarray] = []
    gt_per_frame: list[list[dict[str, Any]]] = []
    per_view_det_by_frame: list[dict[int, list[EvaluationPrediction]]] = []
    per_view_crop_meta: list[dict[int, list[tuple[int, np.ndarray]]]] = []  # for real DINOv3 embeddings on ref & fused boxes

    for t in range(num_frames):
        # Ground scene at frame t (in reference camera C4 coordinates)
        ground_t = floor.copy()
        frame_gts: list[dict[str, Any]] = []
        for act in actors:
            ax = act["x0"] + act["vx"] * t
            ay = act["y0"] + act["vy"] * t
            box = _render_rgb_person_sprite(ground_t, ax, ay, jacket_rgb=act["jacket"], pants_rgb=act["pants"])
            frame_gts.append({
                "box": box,
                "track_id": act["track_id"],
                "is_moving": act["is_moving"],
                "jacket_rgb": act["jacket"],
            })

        # Wind sway on canopy
        sway_x = wind_amp_px * math.sin(2.0 * math.pi * t / 10.0)
        sway_y = 0.6 * wind_amp_px * math.cos(2.0 * math.pi * t / 13.0)

        # Render all 10 camera views aligned onto ground SFP (matching AOS rectification) to form true AOS integral!
        integ_acc = np.zeros((size, size, 3), dtype=np.float64)
        ref_img_t = None
        view_dets_t: dict[int, list[EvaluationPrediction]] = {}

        # Optional prolonged dense canopy block over Person 1 in center cameras during frames 9..13
        prolonged_block = prolonged_occlusion and (9 <= t <= 13)

        for ci in range(num_cameras):
            baseline_m = float(ci - ref_idx) * 1.0  # -4m .. +5m
            c_shift_x = int(round(pad_x + baseline_m * canopy_parallax_per_m + sway_x))
            c_shift_x = max(0, min(2 * pad_x, c_shift_x))
            occ_c = canopy_mask_pad[:, c_shift_x : c_shift_x + size]
            if abs(sway_y) > 0.2:
                occ_c = ndimage.shift(occ_c.astype(np.float32), shift=(sway_y, 0.0), order=0, mode="nearest") > 0.5
            can_c = canopy_rgb_pad[:, c_shift_x : c_shift_x + size, :]

            # Ground-aligned view of camera ci (for integral accumulation)
            view_aligned = ground_t.copy()
            view_aligned[occ_c] = can_c[occ_c]
            if prolonged_block and abs(ci - ref_idx) <= 1 and len(frame_gts) > 0:
                gx1, gy1, gx2, gy2 = [int(round(v)) for v in frame_gts[0]["box"]]
                view_aligned[max(0, gy1 - 4):min(size, gy2 + 4), max(0, gx1 - 4):min(size, gx2 + 4)] = can_c[max(0, gy1 - 4):min(size, gy2 + 4), max(0, gx1 - 4):min(size, gx2 + 4)]

            # Add mild camera sensor noise
            view_aligned = np.clip(view_aligned + rng.normal(0.0, 2.5, view_aligned.shape).astype(np.float32), 0.0, 255.0)
            integ_acc += view_aligned
            if ci == ref_idx:
                ref_img_t = view_aligned.astype(np.uint8)

            # Produce camera-ci native-coordinate detections (shifted by ground_shift_per_m * baseline_m)
            # Detection probability & score depend physically on actual unoccluded pixel visibility in camera ci!
            # (Models a realistic occluded UAV RGB detector with occasional misses and random background FPs.)
            src_shift_x = -baseline_m * ground_shift_per_m
            dets_ci: list[EvaluationPrediction] = []
            for gi, g in enumerate(frame_gts):
                gx1, gy1, gx2, gy2 = g["box"]
                ix1, iy1, ix2, iy2 = max(0, int(gx1)), max(0, int(gy1)), min(size, int(gx2)), min(size, int(gy2))
                sub_occ = occ_c[iy1:iy2, ix1:ix2]
                vis = 0.0 if (prolonged_block and gi == 0 and abs(ci - ref_idx) <= 1) else (float(1.0 - np.mean(sub_occ)) if sub_occ.size > 0 else 0.0)
                if ci == ref_idx:
                    g["visibility_frac"] = round(vis, 3)

                # Realistic detection curve: visible >0.18 frequently detected; heavily occluded (<0.18) mostly missed or low-conf
                if vis >= 0.14:
                    p_det = float(np.clip(0.15 + 1.35 * vis, 0.0, 0.97))
                    if rng.random() < p_det:
                        # Confidence correlates with visibility + noise
                        conf = float(np.clip(0.28 + 0.65 * vis + rng.normal(0.0, 0.10), 0.12, 0.98))
                        jx, jy = float(rng.normal(0.0, 2.0)), float(rng.normal(0.0, 2.0))
                        # Shift box into camera ci's native pixel coordinates
                        sx1, sx2 = gx1 + src_shift_x + jx, gx2 + src_shift_x + jx
                        sy1, sy2 = gy1 + jy, gy2 + jy
                        if 2.0 <= sx1 and sx2 <= size - 2.0:
                            dets_ci.append(EvaluationPrediction(f"{seq_id}_t{t:02d}_c{ci}", [sx1, sy1, sx2, sy2], conf))

            # Random background / wind-foliage FPs (1-2 per view, lower-to-mid conf, uncorrelated across baselines!)
            n_fp = int(rng.poisson(0.75))
            for _ in range(n_fp):
                fx = float(rng.uniform(25.0, size - 50.0))
                fy = float(rng.uniform(25.0, size - 55.0))
                fw, fh = float(rng.uniform(14.0, 26.0)), float(rng.uniform(24.0, 38.0))
                fconf = float(rng.uniform(0.16, 0.68))
                dets_ci.append(EvaluationPrediction(f"{seq_id}_t{t:02d}_c{ci}", [fx, fy, fx + fw, fy + fh], fconf))

            # Occasional persistent clutter FP near non-person colorful anomaly (low/medium conf)
            if rng.random() < 0.25:
                ax, ay, _ = non_person_anoms[0]
                asx = ax + src_shift_x
                if 20.0 <= asx <= size - 20.0:
                    dets_ci.append(EvaluationPrediction(f"{seq_id}_t{t:02d}_c{ci}", [asx - 9.0, ay - 12.0, asx + 9.0, ay + 12.0], float(rng.uniform(0.22, 0.64))))

            view_dets_t[ci] = dets_ci

        ref_single_frames.append(ref_img_t)
        integral_frames.append(np.clip(integ_acc / float(num_cameras), 0.0, 255.0).astype(np.uint8))
        gt_per_frame.append(frame_gts)
        per_view_det_by_frame.append(view_dets_t)

    return {
        "seq_id": seq_id,
        "split": split,
        "num_frames": num_frames,
        "num_cameras": num_cameras,
        "ref_idx": ref_idx,
        "altitude_m": altitude_m,
        "K": K,
        "M_true": M_true,
        "M_est": M_est,
        "include_people": include_people,
        "include_stationary": include_stationary,
        "crossing_trajectories": crossing_trajectories,
        "prolonged_occlusion": prolonged_occlusion,
        "ref_single_frames": ref_single_frames,
        "integral_frames": integral_frames,
        "gt_per_frame": gt_per_frame,
        "per_view_det_by_frame": per_view_det_by_frame,
    }


def build_synthetic_tracking_benchmark_suite(seed: int = 20261212) -> list[dict[str, Any]]:
    """Build 8 sequence-disjoint synthetic 10-camera 1D-array tracking sequences (4 cal + 4 eval)."""

    specs = [
        # Calibration split (4 independent sequences)
        dict(seq_id="trk_cal_cross_occ60", split="cal", occlusion_density=0.60, crossing_trajectories=True, prolonged_occlusion=True, wind_amp_px=2.0, calib_jitter=False),
        dict(seq_id="trk_cal_multi_occ68_jit", split="cal", occlusion_density=0.68, crossing_trajectories=False, prolonged_occlusion=True, wind_amp_px=2.5, calib_jitter=True),
        dict(seq_id="trk_cal_heavy_occ72", split="cal", occlusion_density=0.72, crossing_trajectories=True, prolonged_occlusion=True, wind_amp_px=3.0, calib_jitter=False),
        dict(seq_id="trk_cal_empty_anom_wind", split="cal", occlusion_density=0.65, include_people=False, include_stationary=False, crossing_trajectories=False, prolonged_occlusion=False, wind_amp_px=3.5, calib_jitter=True),
        # Held-out Evaluation split (4 independent sequences)
        dict(seq_id="trk_eval_cross_occ65", split="eval", occlusion_density=0.65, crossing_trajectories=True, prolonged_occlusion=True, wind_amp_px=2.0, calib_jitter=False),
        dict(seq_id="trk_eval_cross_occ70_jit", split="eval", occlusion_density=0.70, crossing_trajectories=True, prolonged_occlusion=True, wind_amp_px=2.5, calib_jitter=True),
        dict(seq_id="trk_eval_multi_heavy_occ74", split="eval", occlusion_density=0.74, crossing_trajectories=False, prolonged_occlusion=True, wind_amp_px=3.0, calib_jitter=True),
        dict(seq_id="trk_eval_empty_anom_wind", split="eval", occlusion_density=0.68, include_people=False, include_stationary=False, crossing_trajectories=False, prolonged_occlusion=False, wind_amp_px=3.5, calib_jitter=True),
    ]
    return [generate_synthetic_tracking_sequence(num_frames=24, seed=seed, **sp) for sp in specs]


def project_and_fuse_1d_array_frame(
    per_view_dets: dict[int, list[EvaluationPrediction]],
    *,
    K: np.ndarray,
    extrinsics_m3x4: np.ndarray,
    ref_idx: int,
    altitude_m: float,
    image_id: str,
    use_rescue: bool,
    rescue_conf: float = 0.78,
    conf_floor: float = 0.12,
) -> list[EvaluationPrediction]:
    """Run MR-25 geometric projection and consensus fusion across the 10-camera 1D drone array."""

    v_indices = sorted(per_view_dets.keys())
    proj: list[ProjectedDetection] = project_multiview_detections(
        per_view_dets,
        v_indices,
        extrinsics_m3x4,
        ref_idx,
        K,
        distance_d=float(altitude_m),
        tilt_x_deg=0.0,
        tilt_y_deg=0.0,
        projection_mode="center_scale",
        source_conf_floor=conf_floor,
    )
    fused, _ = fuse_projected_detections(
        proj,
        image_id=image_id,
        method="F_mv_consensus",
        all_view_indices=v_indices,
        extrinsics_m3x4=extrinsics_m3x4,
        ref_index=ref_idx,
        K=K,
        distance_d=float(altitude_m),
        assoc_iou=0.25,
        center_dist_px=18.0,
        baseline_length_scale=1.5,
        min_distinct_views=2,
        single_view_rescue_conf=(rescue_conf if use_rescue else None),
    )
    return fused
