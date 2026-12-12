"""MR-21: Synthetic Aperture Anomaly Imaging (SAAI) for Through-Foliage SAR Detection.

Implements:
1. Official Zenodo 7867080 SAAI archive audit and direct ZIP loading (without duplicate
   extraction), reproducing Nathan & Bimber (2023) Remote Sensing 15(18):4369.
2. Numerically audited Reed–Xiaoli (RX) anomaly detection separating:
   - Genuine 3-band RGB/multispectral RX: ``(x - mu)^T (Sigma + eps I)^{-1} (x - mu)``
   - Adapted 1-band grayscale thermal univariate RX (symmetric ``z^2`` and signed hot-target
     ``max(0, z)^2``), explicitly distinguished from multispectral RX and artificial colormaps.
3. All five SAAI integration orders on calibrated multi-view stacks:
   - ``A_single_rx``: Single-view RX on reference frame
   - ``B_integral_then_rx``: Image integration followed by RX (``AD_on_integral``)
   - ``C_binary_rx_then_integrate``: Independent binary RX masks -> geometric integration (exact SAAI)
   - ``D_continuous_rx_then_integrate``: Continuous per-view RX scores -> geometric integration
   - ``E_robust_diversity_weighted_saai``: MAD-normalized RX -> baseline-diversity weighted integration
4. Controlled synthetic 3D AOS SAAI benchmark spanning sparse/medium/dense vegetation,
   shaded vs. sunlit clutter, RGB vs. thermal, person anomalies, non-person anomalous objects,
   empty forests, and camera pose errors, with strict pixel-level vs. person-detection metric
   separation.
5. Supervised detector integration helpers for Approaches 4–8 (pure SAAI alerts, SAAI confidence
   reranking without dropping low-SAAI people, SAAI high-confidence candidate rescue layered on
   exact canonical MR-25, SAAI-guided proposal verification, and anomaly-guided selective SAHI
   tile routing).
"""

from __future__ import annotations

import hashlib
import io
import math
import zipfile
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from PIL import Image
from scipy import ndimage

from . import aos_pose_correction as apc
from . import aos_visibility as av
from .detection import box_iou
from .evaluation import EvaluationGroundTruth, EvaluationPrediction
from .mr25_multiview_fusion import (
    compute_sfp_homography_ref_to_src,
    compute_view_independence_weights,
)


PROTECTED_TEST_TOKENS: tuple[str, ...] = (
    "test1376",
    "test900",
    "aos_test",
    "forestbelongings_test",
    "wisard_test",
    "airesq_test",
)


def assert_mr21_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard split-isolation guard blocking any protected TEST partition or AOS TEST scene."""

    low = str(split_name).strip().lower()
    if low == "test" or any(tok in low for tok in PROTECTED_TEST_TOKENS):
        raise ValueError(f"Protected TEST split '{split_name}' is strictly blocked in MR-21.")
    if scene is not None:
        av.assert_non_test_scene(split_name.upper() if low in ("train", "valid", "test") else "TRAIN", scene)


# ---------------------------------------------------------------------------
# 1. Official Zenodo 7867080 SAAI Archive Audit & Loader
# ---------------------------------------------------------------------------

OFFICIAL_SAAI_ZENODO_RECORD = 7867080
OFFICIAL_SAAI_ZIP_BYTES = 123_321_012
OFFICIAL_SAAI_ZIP_MD5 = "5a5514df086b3f953e517778d082dc4b"
SAAI_CONDITIONS: tuple[str, ...] = ("cloudy", "sunny")
SAAI_DENSITIES: tuple[str, ...] = ("density_300", "density_400", "density_500")


def audit_saai_archive(zip_path: Path, *, verify_hashes: bool = True) -> dict[str, Any]:
    """Audit the official Zenodo 7867080 Data.zip archive without extracting duplicates."""

    zip_path = Path(zip_path)
    if not zip_path.is_file():
        raise FileNotFoundError(f"Missing official SAAI archive: {zip_path}")

    size_bytes = int(zip_path.stat().st_size)
    md5_hex = None
    sha256_hex = None
    if verify_hashes:
        h_md5 = hashlib.md5()
        h_sha = hashlib.sha256()
        with zip_path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h_md5.update(chunk)
                h_sha.update(chunk)
        md5_hex = h_md5.hexdigest()
        sha256_hex = h_sha.hexdigest()

    scenarios: list[dict[str, Any]] = []
    videos: list[str] = []
    other_files: list[str] = []
    has_thermal = False
    has_real_field = False
    has_camera_poses = False
    has_gt_masks = False
    has_person_boxes = False

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad_member = zf.testzip()
        names = [n for n in zf.namelist() if not n.endswith("/")]
        for n in names:
            nl = n.lower()
            if nl.endswith((".mp4", ".avi", ".mov")):
                videos.append(n)
            elif any(k in nl for k in ("pose", "calib", "intrinsic", "extrinsic", ".json", ".yaml", ".xml")):
                has_camera_poses = True
                other_files.append(n)
            elif any(k in nl for k in ("thermal", "_ir", "flir", "lwir")):
                has_thermal = True
            elif any(k in nl for k in ("mask", "gt_", "groundtruth", "label", ".txt", ".csv")):
                has_gt_masks = True
                other_files.append(n)
            elif "real" in nl or "field" in nl:
                has_real_field = True

        for cond in SAAI_CONDITIONS:
            for dens in SAAI_DENSITIES:
                prefix = f"Data/simulated_data/{cond}/{dens}/"
                singles = sorted(
                    [n for n in names if n.startswith(prefix + "single_images/") and n.endswith(".png")],
                    key=lambda s: int(Path(s).stem),
                )
                rx_imgs = sorted(
                    [n for n in names if n.startswith(prefix + "SAAI/Rx_images/") and n.endswith(".png")],
                    key=lambda s: int(Path(s).stem),
                )
                integral_path = prefix + "AD_on_integral/integral.png"
                ad_int_path = prefix + "AD_on_integral/AD_on_integral.png"
                saai_path = prefix + "SAAI/SAAI.png"
                if not singles:
                    continue

                sample_single = np.asarray(Image.open(io.BytesIO(zf.read(singles[0]))))
                sample_rx = np.asarray(Image.open(io.BytesIO(zf.read(rx_imgs[0]))))
                saai_img = np.asarray(Image.open(io.BytesIO(zf.read(saai_path))), dtype=np.float32)
                if saai_img.ndim == 3:
                    saai_gray = saai_img.mean(axis=2)
                else:
                    saai_gray = saai_img

                rx_stack = []
                for rp in rx_imgs:
                    arr = np.asarray(Image.open(io.BytesIO(zf.read(rp))), dtype=np.float32)
                    rx_stack.append(arr.mean(axis=2) if arr.ndim == 3 else arr)
                rx_mean = np.mean(np.stack(rx_stack, axis=0), axis=0)
                mae_rx_vs_saai = float(np.mean(np.abs(rx_mean - saai_gray)))
                corr_rx_vs_saai = float(np.corrcoef(rx_mean.ravel(), saai_gray.ravel())[0, 1])

                int_img = np.asarray(Image.open(io.BytesIO(zf.read(integral_path))), dtype=np.float32)
                single_stack = np.stack(
                    [np.asarray(Image.open(io.BytesIO(zf.read(sp))), dtype=np.float32) for sp in singles],
                    axis=0,
                )
                mae_single_mean_vs_int = float(np.mean(np.abs(single_stack.mean(axis=0) - int_img)))

                scenarios.append(
                    {
                        "scenario_id": f"{cond}_{dens}",
                        "condition": cond,
                        "density_trees_per_ha": int(dens.split("_")[1]),
                        "num_single_images": len(singles),
                        "num_rx_images": len(rx_imgs),
                        "image_shape": list(sample_single.shape),
                        "rx_unique_values": int(len(np.unique(sample_rx))),
                        "has_integral": integral_path in names,
                        "has_ad_on_integral": ad_int_path in names,
                        "has_saai": saai_path in names,
                        "mae_mean_rx_vs_official_saai_u8": round(mae_rx_vs_saai, 4),
                        "corr_mean_rx_vs_official_saai": round(corr_rx_vs_saai, 6),
                        "mae_mean_single_vs_official_integral_u8": round(mae_single_mean_vs_int, 4),
                    }
                )

    return {
        "zenodo_record": OFFICIAL_SAAI_ZENODO_RECORD,
        "archive_name": zip_path.name,
        "size_bytes": size_bytes,
        "expected_bytes": OFFICIAL_SAAI_ZIP_BYTES,
        "size_matches_official": size_bytes == OFFICIAL_SAAI_ZIP_BYTES,
        "md5": md5_hex,
        "md5_matches_official": (md5_hex == OFFICIAL_SAAI_ZIP_MD5) if md5_hex else None,
        "sha256": sha256_hex,
        "zip_crc_ok": bad_member is None,
        "total_files": len(names),
        "num_scenarios": len(scenarios),
        "videos": videos,
        "other_metadata_files": other_files,
        "modality": "simulated_rgb_only",
        "has_real_field_images": has_real_field,
        "has_thermal_images": has_thermal,
        "has_camera_poses": has_camera_poses,
        "has_target_gt_masks": has_gt_masks,
        "has_person_box_annotations": has_person_boxes,
        "scenarios": scenarios,
    }


def load_saai_scene_from_zip(zip_path: Path, condition: str, density: str) -> dict[str, Any]:
    """Load one official simulated RGB SAAI scenario directly from Data.zip."""

    prefix = f"Data/simulated_data/{condition}/{density}/"
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        singles = sorted(
            [n for n in names if n.startswith(prefix + "single_images/") and n.endswith(".png")],
            key=lambda s: int(Path(s).stem),
        )
        rx_imgs = sorted(
            [n for n in names if n.startswith(prefix + "SAAI/Rx_images/") and n.endswith(".png")],
            key=lambda s: int(Path(s).stem),
        )

        def _read_rgb(name: str) -> np.ndarray:
            arr = np.asarray(Image.open(io.BytesIO(zf.read(name))).convert("RGB"), dtype=np.float32) / 255.0
            return arr

        def _read_gray(name: str) -> np.ndarray:
            arr = np.asarray(Image.open(io.BytesIO(zf.read(name))).convert("L"), dtype=np.float32) / 255.0
            return arr

        return {
            "scenario_id": f"{condition}_{density}",
            "condition": condition,
            "density_trees_per_ha": int(density.split("_")[1]),
            "single_images": [_read_rgb(p) for p in singles],
            "official_integral": _read_rgb(prefix + "AD_on_integral/integral.png"),
            "official_ad_on_integral": _read_gray(prefix + "AD_on_integral/AD_on_integral.png"),
            "official_rx_images": [_read_gray(p) for p in rx_imgs],
            "official_saai": _read_gray(prefix + "SAAI/SAAI.png"),
        }


# ---------------------------------------------------------------------------
# 2. Numerically Audited Reed–Xiaoli (RX) Detector (RGB 3-Band vs Thermal 1-Band)
# ---------------------------------------------------------------------------


def compute_rx_map_conditioned(
    img: np.ndarray,
    *,
    mode: str = "rgb_3d",
    reg_eps: float = 1e-3,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Compute Reed–Xiaoli (RX) anomaly map with explicit covariance conditioning audit.

    Modes:
    - ``rgb_3d``: Genuine 3-band Reed–Xiaoli Mahalanobis distance
      ``(x - mu)^T (Sigma + eps I)^{-1} (x - mu)``.
    - ``thermal_1d_abs``: Adapted 1-band univariate grayscale squared z-score
      ``(x - mu)^2 / (var + eps)`` (explicitly NOT multispectral RX).
    - ``thermal_1d_hot``: Adapted 1-band warm-target positive squared z-score
      ``max(0, (x - mu))^2 / (var + eps)`` for thermal SAR person prior.
    """

    arr = np.asarray(img, dtype=np.float64)
    if arr.max() > 1.5:
        arr = arr / 255.0

    if mode == "rgb_3d":
        if arr.ndim != 3 or arr.shape[2] < 3:
            raise ValueError(f"mode='rgb_3d' requires (H, W, 3) RGB input, got shape {arr.shape}")
        x_hwc = arr[:, :, :3]
        H, W, C = x_hwc.shape
        flat = x_hwc.reshape(-1, C)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool).reshape(-1)
            bg = flat[vm] if np.any(vm) else flat
        else:
            bg = flat
        mu = np.mean(bg, axis=0)
        centered_bg = bg - mu
        n_bg = max(len(bg), 2)
        cov_raw = (centered_bg.T @ centered_bg) / float(n_bg - 1)
        eig_raw = np.linalg.eigvalsh(cov_raw)
        lam_min_raw = float(eig_raw[0])
        lam_max_raw = float(eig_raw[-1])
        cond_raw = float(lam_max_raw / lam_min_raw) if lam_min_raw > 1e-15 else float("inf")

        cov_reg = cov_raw + float(reg_eps) * np.eye(C, dtype=np.float64)
        eig_reg = np.linalg.eigvalsh(cov_reg)
        lam_min_reg = float(eig_reg[0])
        lam_max_reg = float(eig_reg[-1])
        cond_reg = float(lam_max_reg / max(lam_min_reg, 1e-15))
        inv_cov = np.linalg.pinv(cov_reg) if lam_min_reg <= 1e-12 else np.linalg.inv(cov_reg)

        diff = flat - mu
        # Quadratic form per pixel
        rx_flat = np.einsum("ij,jk,ik->i", diff, inv_cov, diff)
        rx_map = np.maximum(rx_flat.reshape(H, W), 0.0).astype(np.float32)
        if valid_mask is not None:
            rx_map = np.where(np.asarray(valid_mask, dtype=bool), rx_map, 0.0).astype(np.float32)

        diag = {
            "mode": mode,
            "is_genuine_multispectral_rx": True,
            "channels": C,
            "reg_eps": float(reg_eps),
            "eig_min_raw": lam_min_raw,
            "eig_max_raw": lam_max_raw,
            "cond_raw": cond_raw,
            "cond_reg": cond_reg,
            "ill_conditioned_raw": bool((not math.isfinite(cond_raw)) or cond_raw > 1e4),
        }
        return rx_map, diag

    elif mode in ("thermal_1d_abs", "thermal_1d_hot"):
        if arr.ndim == 3:
            gray = arr.mean(axis=2)
        elif arr.ndim == 2:
            gray = arr
        else:
            raise ValueError(f"Unsupported thermal shape {arr.shape}")
        H, W = gray.shape
        flat = gray.reshape(-1)
        if valid_mask is not None:
            vm = np.asarray(valid_mask, dtype=bool).reshape(-1)
            bg = flat[vm] if np.any(vm) else flat
        else:
            bg = flat
        mu = float(np.mean(bg))
        var_raw = float(np.var(bg, ddof=1)) if len(bg) > 1 else 0.0
        var_reg = var_raw + float(reg_eps)
        diff = gray - mu
        if mode == "thermal_1d_hot":
            diff = np.maximum(diff, 0.0)
        rx_map = ((diff * diff) / max(var_reg, 1e-12)).astype(np.float32)
        if valid_mask is not None:
            rx_map = np.where(np.asarray(valid_mask, dtype=bool), rx_map, 0.0).astype(np.float32)
        diag = {
            "mode": mode,
            "is_genuine_multispectral_rx": False,
            "channels": 1,
            "reg_eps": float(reg_eps),
            "var_raw": var_raw,
            "var_reg": var_reg,
            "cond_raw": 1.0 if var_raw > 1e-15 else float("inf"),
            "cond_reg": 1.0,
            "ill_conditioned_raw": bool(var_raw <= 1e-12),
        }
        return rx_map, diag
    else:
        raise ValueError(f"Unknown RX mode: {mode}")


def binarize_rx_map(
    rx_map: np.ndarray,
    *,
    method: str = "quantile",
    quantile: float = 0.985,
    chi2_thr: float | None = None,
    valid_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Threshold an RX anomaly score map into a binary anomaly mask in {0.0, 1.0}."""

    arr = np.asarray(rx_map, dtype=np.float32)
    vals = arr[np.asarray(valid_mask, dtype=bool)] if valid_mask is not None and np.any(valid_mask) else arr.ravel()
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32), 0.0
    if method == "fixed" and chi2_thr is not None:
        thr = float(chi2_thr)
    elif method == "quantile":
        thr = float(np.quantile(vals, float(quantile)))
    elif method == "mad":
        med = float(np.median(vals))
        mad = float(np.median(np.abs(vals - med)))
        thr = med + 6.0 * max(1.4826 * mad, 1e-4)
    else:
        raise ValueError(f"Unsupported binarize method: {method}")
    mask = (arr >= thr).astype(np.float32)
    if valid_mask is not None:
        mask = np.where(np.asarray(valid_mask, dtype=bool), mask, 0.0).astype(np.float32)
    return mask, thr


def robust_normalize_anomaly_map(
    rx_map: np.ndarray,
    *,
    valid_mask: np.ndarray | None = None,
    z_cap: float = 12.0,
) -> np.ndarray:
    """MAD-robust normalization mapping RX scores smoothly into [0, 1] without outlier collapse."""

    arr = np.asarray(rx_map, dtype=np.float32)
    vals = arr[np.asarray(valid_mask, dtype=bool)] if valid_mask is not None and np.any(valid_mask) else arr.ravel()
    if vals.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    scale = 1.4826 * mad
    if scale < 1e-5:
        scale = max(float(np.percentile(vals, 95) - med) / 1.645, 1e-4)
    z = np.clip((arr - med) / max(scale, 1e-5), 0.0, float(z_cap)) / float(z_cap)
    if valid_mask is not None:
        z = np.where(np.asarray(valid_mask, dtype=bool), z, 0.0)
    return z.astype(np.float32)


def minmax_normalize_map(arr: np.ndarray, *, p_hi: float = 99.9) -> np.ndarray:
    """Normalize a non-negative score map into [0, 1] using a robust upper percentile."""

    a = np.asarray(arr, dtype=np.float32)
    lo = float(np.min(a))
    hi = float(np.percentile(a, p_hi))
    if hi - lo <= 1e-7:
        hi = float(np.max(a))
    if hi - lo <= 1e-7:
        return np.zeros_like(a, dtype=np.float32)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Multi-View Geometric Warping & Five SAAI Methods (A–E)
# ---------------------------------------------------------------------------


def warp_map_src_to_ref(
    src_map: np.ndarray,
    m_src: np.ndarray,
    m_ref: np.ndarray,
    K: np.ndarray,
    *,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    order: int = 1,
) -> tuple[np.ndarray, np.ndarray]:
    """Warp a 2D or HxWxC source image/map onto the reference camera via SFP homography."""

    arr = np.asarray(src_map, dtype=np.float32)
    H, W = arr.shape[:2]
    H_ref_to_src = compute_sfp_homography_ref_to_src(
        m_ref, m_src, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg
    )
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    denom = H_ref_to_src[2, 0] * xx + H_ref_to_src[2, 1] * yy + H_ref_to_src[2, 2]
    safe_denom = np.where(np.abs(denom) > 1e-8, denom, 1e-8)
    u_src = (H_ref_to_src[0, 0] * xx + H_ref_to_src[0, 1] * yy + H_ref_to_src[0, 2]) / safe_denom
    v_src = (H_ref_to_src[1, 0] * xx + H_ref_to_src[1, 1] * yy + H_ref_to_src[1, 2]) / safe_denom
    valid = (denom > 1e-8) & (u_src >= 0.0) & (u_src <= W - 1.0) & (v_src >= 0.0) & (v_src <= H - 1.0)
    coords = np.stack([v_src, u_src], axis=0)

    if arr.ndim == 2:
        warped = ndimage.map_coordinates(arr, coords, order=order, mode="constant", cval=0.0).astype(np.float32)
        warped = np.where(valid, warped, 0.0).astype(np.float32)
    else:
        chans = []
        for c in range(arr.shape[2]):
            wc = ndimage.map_coordinates(arr[:, :, c], coords, order=order, mode="constant", cval=0.0).astype(np.float32)
            chans.append(np.where(valid, wc, 0.0).astype(np.float32))
        warped = np.stack(chans, axis=2)
    return warped, valid


def compute_saai_methods_multiview(
    per_view_imgs: Sequence[np.ndarray],
    Ms: Sequence[np.ndarray],
    K: np.ndarray,
    *,
    ref_local_idx: int,
    distance_d: float,
    tilt_x_deg: float = 0.0,
    tilt_y_deg: float = 0.0,
    rx_mode: str = "thermal_1d_hot",
    reg_eps: float = 1e-3,
    binary_quantile: float = 0.985,
    baseline_length_scale: float = 0.65,
) -> dict[str, Any]:
    """Compute Methods A–E on a calibrated multi-view stack in reference camera coordinates.

    Returns dict containing:
    - ``maps``: ``{A_single_rx, B_integral_then_rx, C_binary_rx_then_integrate,
      D_continuous_rx_then_integrate, E_robust_diversity_weighted_saai}`` all normalized to [0, 1]
    - ``raw_maps``: unnormalized score maps for exact diagnostic inspection
    - ``integral_image``: geometrically integrated image in reference frame
    - ``rx_diagnostics``: conditioning diagnostics on reference & integral views
    - ``diversity_weights``: per-view MR-25 Gaussian baseline-diversity weights
    """

    n_views = len(per_view_imgs)
    if n_views == 0:
        raise ValueError("per_view_imgs must be non-empty")
    m_ref = np.asarray(Ms[ref_local_idx], dtype=np.float64)
    ref_img = np.asarray(per_view_imgs[ref_local_idx], dtype=np.float32)
    if ref_img.max() > 1.5:
        ref_img = ref_img / 255.0
    H, W = ref_img.shape[:2]

    centers = np.stack([av.camera_center_from_m3x4(np.asarray(m, dtype=np.float64)) for m in Ms], axis=0)
    div_weights, _, _ = compute_view_independence_weights(centers, length_scale=baseline_length_scale)
    div_weights = np.asarray(div_weights, dtype=np.float64)
    if np.sum(div_weights) <= 1e-12:
        div_weights = np.ones(n_views, dtype=np.float64)
    div_weights = div_weights / float(np.sum(div_weights)) * float(n_views)

    # Method A: Single-view RX on reference frame
    rx_ref, diag_ref = compute_rx_map_conditioned(ref_img, mode=rx_mode, reg_eps=reg_eps)

    # Accumulators in reference coordinates
    img_sum = np.zeros_like(ref_img, dtype=np.float64)
    cnt_sum = np.zeros((H, W), dtype=np.float64)
    bin_rx_sum = np.zeros((H, W), dtype=np.float64)
    cont_rx_sum = np.zeros((H, W), dtype=np.float64)
    rob_w_sum = np.zeros((H, W), dtype=np.float64)
    w_cnt_sum = np.zeros((H, W), dtype=np.float64)

    cond_raw_list: list[float] = []
    cond_reg_list: list[float] = []

    for i in range(n_views):
        im_i = np.asarray(per_view_imgs[i], dtype=np.float32)
        if im_i.max() > 1.5:
            im_i = im_i / 255.0
        rx_i, diag_i = compute_rx_map_conditioned(im_i, mode=rx_mode, reg_eps=reg_eps)
        cond_raw_list.append(float(diag_i["cond_raw"]))
        cond_reg_list.append(float(diag_i["cond_reg"]))

        bin_i, _ = binarize_rx_map(rx_i, method="quantile", quantile=binary_quantile)
        cont_i = minmax_normalize_map(rx_i, p_hi=99.9)
        rob_i = robust_normalize_anomaly_map(rx_i, z_cap=12.0)

        if i == ref_local_idx:
            w_img = im_i
            w_bin = bin_i
            w_cont = cont_i
            w_rob = rob_i
            valid = np.ones((H, W), dtype=bool)
        else:
            m_src = np.asarray(Ms[i], dtype=np.float64)
            w_img, valid = warp_map_src_to_ref(
                im_i, m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg, order=1
            )
            w_bin, _ = warp_map_src_to_ref(
                bin_i, m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg, order=1
            )
            w_cont, _ = warp_map_src_to_ref(
                cont_i, m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg, order=1
            )
            w_rob, _ = warp_map_src_to_ref(
                rob_i, m_src, m_ref, K, distance_d=distance_d, tilt_x_deg=tilt_x_deg, tilt_y_deg=tilt_y_deg, order=1
            )

        v_f = valid.astype(np.float64)
        if ref_img.ndim == 3:
            img_sum += w_img.astype(np.float64) * v_f[:, :, None]
        else:
            img_sum += w_img.astype(np.float64) * v_f
        cnt_sum += v_f
        bin_rx_sum += w_bin.astype(np.float64) * v_f
        cont_rx_sum += w_cont.astype(np.float64) * v_f
        wi = float(div_weights[i])
        rob_w_sum += (wi * w_rob.astype(np.float64)) * v_f
        w_cnt_sum += wi * v_f

    valid_any = cnt_sum > 0.5
    safe_cnt = np.maximum(cnt_sum, 1.0)
    safe_wcnt = np.maximum(w_cnt_sum, 1e-6)
    if ref_img.ndim == 3:
        integral_img = (img_sum / safe_cnt[:, :, None]).astype(np.float32)
    else:
        integral_img = (img_sum / safe_cnt).astype(np.float32)

    # Method B: Integral image -> RX
    rx_int, diag_int = compute_rx_map_conditioned(integral_img, mode=rx_mode, reg_eps=reg_eps, valid_mask=valid_any)

    # Method C: Binary RX -> geometric integration (exact SAAI reproduction)
    saai_bin = np.where(valid_any, bin_rx_sum / safe_cnt, 0.0).astype(np.float32)
    # Method D: Continuous RX -> geometric integration
    saai_cont = np.where(valid_any, cont_rx_sum / safe_cnt, 0.0).astype(np.float32)
    # Method E: Robust MAD RX -> baseline-diversity weighted integration
    saai_rob_div = np.where(valid_any, rob_w_sum / safe_wcnt, 0.0).astype(np.float32)

    raw_maps = {
        "A_single_rx": rx_ref,
        "B_integral_then_rx": rx_int,
        "C_binary_rx_then_integrate": saai_bin,
        "D_continuous_rx_then_integrate": saai_cont,
        "E_robust_diversity_weighted_saai": saai_rob_div,
    }
    norm_maps = {
        "A_single_rx": robust_normalize_anomaly_map(rx_ref, z_cap=12.0),
        "B_integral_then_rx": robust_normalize_anomaly_map(rx_int, valid_mask=valid_any, z_cap=12.0),
        "C_binary_rx_then_integrate": np.clip(saai_bin, 0.0, 1.0).astype(np.float32),
        "D_continuous_rx_then_integrate": minmax_normalize_map(saai_cont, p_hi=99.9),
        "E_robust_diversity_weighted_saai": minmax_normalize_map(saai_rob_div, p_hi=99.9),
    }

    return {
        "maps": norm_maps,
        "raw_maps": raw_maps,
        "integral_image": integral_img,
        "valid_mask": valid_any,
        "rx_diagnostics": {
            "ref": diag_ref,
            "integral": diag_int,
            "mean_view_cond_raw": float(np.mean([c for c in cond_raw_list if math.isfinite(c)]))
            if any(math.isfinite(c) for c in cond_raw_list)
            else float("inf"),
            "mean_view_cond_reg": float(np.mean(cond_reg_list)),
        },
        "diversity_weights": div_weights.tolist(),
    }


# ---------------------------------------------------------------------------
# 4. Pixel-Level Anomaly Evaluation (Strictly Separate from Person Detection!)
# ---------------------------------------------------------------------------


def _binary_auroc_and_ap(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    """Fast exact ROC-AUC and Average Precision for binary pixel labels."""

    y = np.asarray(labels, dtype=np.int32).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int(np.sum(y == 1))
    n_neg = int(np.sum(y == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = tp / float(n_pos)
    fpr = fp / float(n_neg)
    _trapz = getattr(np, "trapezoid", np.trapz)
    auroc = float(_trapz(tpr, fpr))
    prec = tp / np.maximum(tp + fp, 1)
    ap = float(np.sum(prec[y_sorted == 1]) / float(n_pos))
    return auroc, ap


def evaluate_pixel_anomaly_map(
    score_map: np.ndarray,
    target_mask: np.ndarray,
    *,
    non_person_mask: np.ndarray | None = None,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate a pixel-level anomaly map strictly on pixel/visibility metrics.

    Explicitly separates:
    - Target pixel visibility (CNR = (mu_target - mu_bg) / (std_bg + eps))
    - Pixel-level AUROC and AP against true person pixels
    - Pixel-level precision & recall at ``threshold``
    - Background anomaly density (fraction of non-target pixels above ``threshold``)
    - Non-person anomaly alert rate (fraction of non-person anomalous object pixels above ``threshold``)
    """

    s = np.asarray(score_map, dtype=np.float64)
    tm = np.asarray(target_mask, dtype=bool)
    bg_mask = ~tm
    if non_person_mask is not None:
        npm = np.asarray(non_person_mask, dtype=bool)
        clean_bg = bg_mask & (~npm)
    else:
        npm = np.zeros_like(tm, dtype=bool)
        clean_bg = bg_mask

    pred_pos = s >= float(threshold)
    n_tgt = int(np.sum(tm))
    n_bg = int(np.sum(bg_mask))
    n_np = int(np.sum(npm))

    bg_vals = s[clean_bg] if np.any(clean_bg) else s.ravel()
    bg_mean = float(np.mean(bg_vals))
    bg_std = float(np.std(bg_vals))
    bg_anom_density = float(np.mean(pred_pos[bg_mask])) if n_bg > 0 else 0.0
    np_alert_rate = float(np.mean(pred_pos[npm])) if n_np > 0 else float("nan")
    np_mean_score = float(np.mean(s[npm])) if n_np > 0 else float("nan")

    if n_tgt == 0:
        return {
            "has_target": False,
            "target_visibility_cnr": float("nan"),
            "target_mean": float("nan"),
            "bg_mean": bg_mean,
            "pixel_auroc": float("nan"),
            "pixel_ap": float("nan"),
            "pixel_precision": 0.0,
            "pixel_recall": float("nan"),
            "bg_anomaly_density": bg_anom_density,
            "non_person_alert_rate": np_alert_rate,
            "non_person_mean_score": np_mean_score,
        }

    tgt_mean = float(np.mean(s[tm]))
    cnr = (tgt_mean - bg_mean) / max(bg_std, 1e-4)
    auroc, ap = _binary_auroc_and_ap(s, tm.astype(np.int32))
    tp_px = int(np.sum(pred_pos & tm))
    fp_px = int(np.sum(pred_pos & bg_mask))
    px_prec = float(tp_px / max(tp_px + fp_px, 1)) if (tp_px + fp_px) > 0 else 0.0
    px_rec = float(tp_px / n_tgt)

    return {
        "has_target": True,
        "target_visibility_cnr": float(cnr),
        "target_mean": tgt_mean,
        "bg_mean": bg_mean,
        "pixel_auroc": auroc,
        "pixel_ap": ap,
        "pixel_precision": px_prec,
        "pixel_recall": px_rec,
        "bg_anomaly_density": bg_anom_density,
        "non_person_alert_rate": np_alert_rate,
        "non_person_mean_score": np_mean_score,
    }


# ---------------------------------------------------------------------------
# 5. Controlled Synthetic 3D AOS SAAI Benchmark (RGB & Thermal, Cal/Eval)
# ---------------------------------------------------------------------------


def _render_synthetic_saai_scene(
    *,
    rng: np.random.Generator,
    modality: str,
    veg_density: float,
    illumination: str,
    include_persons: bool,
    include_non_person: bool,
    pose_noise_t: float = 0.0,
    pose_noise_deg: float = 0.0,
    H: int = 160,
    W: int = 160,
    grid_rows: int = 3,
    grid_cols: int = 5,
    altitude: float = 32.0,
    canopy_height: float = 10.0,
    baseline_m: float = 2.8,
) -> dict[str, Any]:
    """Generate a geometrically consistent 3D synthetic forest scene with ground targets & foliage."""

    K = np.array([[220.0, 0.0, W / 2.0], [0.0, 220.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Camera grid looking straight down (+Z down to ground z = altitude)
    Ms_true: list[np.ndarray] = []
    cx_off = (grid_cols - 1) * 0.5
    cy_off = (grid_rows - 1) * 0.5
    for r in range(grid_rows):
        for c in range(grid_cols):
            cam_c = np.array([(c - cx_off) * baseline_m, (r - cy_off) * baseline_m, 0.0], dtype=np.float64)
            M = np.zeros((3, 4), dtype=np.float64)
            M[:, :3] = np.eye(3, dtype=np.float64)
            M[:, 3] = -cam_c
            Ms_true.append(M)
    ref_idx = (grid_rows // 2) * grid_cols + (grid_cols // 2)

    if pose_noise_t > 0.0 or pose_noise_deg > 0.0:
        perturbed_arr, _ = apc.perturb_extrinsics(
            np.stack(Ms_true, axis=0),
            anchor_index=ref_idx,
            trans_sigma_xy=float(pose_noise_t),
            trans_sigma_z=float(pose_noise_t) * 0.5,
            rot_sigma_xy_deg=float(pose_noise_deg),
            rot_sigma_z_deg=float(pose_noise_deg),
            seed=int(rng.integers(1, 2**31 - 1)),
        )
        Ms_used = [perturbed_arr[i] for i in range(len(Ms_true))]
    else:
        Ms_used = [M.copy() for M in Ms_true]

    # World ground plane at z = altitude; canopy plane at z = altitude - canopy_height
    z_g = float(altitude)
    z_c = float(altitude - canopy_height)
    # Ground texture in world coordinates [-16, 16]m x [-16, 16]m at 0.125 m/px
    g_res = 256
    g_span = 26.0

    def _smooth_noise(scale_px: float) -> np.ndarray:
        raw = rng.normal(0.0, 1.0, size=(g_res, g_res))
        return ndimage.gaussian_filter(raw, sigma=scale_px)

    n_low = _smooth_noise(7.0)
    n_hi = _smooth_noise(2.0)

    if modality == "rgb":
        ground = np.zeros((g_res, g_res, 3), dtype=np.float32)
        base_r = 0.24 if illumination == "shaded" else 0.30
        base_g = 0.30 if illumination == "shaded" else 0.36
        base_b = 0.17 if illumination == "shaded" else 0.21
        ground[:, :, 0] = base_r + 0.045 * n_low + 0.025 * n_hi
        ground[:, :, 1] = base_g + 0.055 * n_low + 0.025 * n_hi
        ground[:, :, 2] = base_b + 0.030 * n_low + 0.015 * n_hi
        if illumination == "sunlit":
            # Sun flecks on forest floor (bright neutral-yellow clutter)
            flecks = _smooth_noise(3.5) > 0.85
            ground[flecks] += np.array([0.24, 0.23, 0.14], dtype=np.float32)
        ground = np.clip(ground, 0.02, 0.98)
    else:
        base_t = 0.30 if illumination == "shaded" else 0.38
        ground = base_t + 0.055 * n_low + 0.028 * n_hi
        if illumination == "sunlit":
            # Warm sunlit ground/rock patches causing thermal variability
            warm_patches = _smooth_noise(4.0) > 1.05
            ground = np.where(warm_patches, ground + 0.26, ground)
        ground = np.clip(ground, 0.02, 0.98).astype(np.float32)

    # Paint persons and non-person anomalies onto ground plane + record exact world bboxes
    person_centers_w: list[tuple[float, float]] = []
    non_person_centers_w: list[tuple[float, float]] = []
    gy_idx, gx_idx = np.meshgrid(np.arange(g_res), np.arange(g_res), indexing="ij")
    wx_grid = (gx_idx / float(g_res - 1) - 0.5) * g_span
    wy_grid = (gy_idx / float(g_res - 1) - 0.5) * g_span

    person_mask_world = np.zeros((g_res, g_res), dtype=bool)
    non_person_mask_world = np.zeros((g_res, g_res), dtype=bool)

    if include_persons:
        candidates = [(-2.6, -1.8), (2.4, 1.9)]
        for px, py in candidates:
            px_j = px + float(rng.uniform(-0.8, 0.8))
            py_j = py + float(rng.uniform(-0.8, 0.8))
            person_centers_w.append((px_j, py_j))
            # Human silhouette ~ 0.9m x 1.5m lying/standing footprint
            pm = (((wx_grid - px_j) / 0.52) ** 2 + ((wy_grid - py_j) / 0.82) ** 2) <= 1.0
            person_mask_world |= pm
            if modality == "rgb":
                # High-vis jacket / distinct clothing color against green/brown forest
                jacket = np.array([0.86, 0.24, 0.16], dtype=np.float32)
                ground[pm] = np.clip(jacket + rng.normal(0.0, 0.02, size=(int(np.sum(pm)), 3)), 0.0, 1.0)
            else:
                # Warm human body signature
                ground[pm] = np.clip(0.84 + rng.normal(0.0, 0.025, size=int(np.sum(pm))), 0.0, 1.0)

    if include_non_person:
        # Non-person anomalous object (e.g., bright blue/yellow backpack or hot sunlit rock/vehicle hood)
        npx = float(rng.uniform(-3.0, 3.0))
        npy = float(rng.uniform(-0.3, 0.3))
        if any(math.hypot(npx - px, npy - py) < 2.2 for px, py in person_centers_w):
            npx = -npx
            npy = 2.6
        non_person_centers_w.append((npx, npy))
        npm = (((wx_grid - npx) / 0.65) ** 2 + ((wy_grid - npy) / 0.55) ** 2) <= 1.0
        non_person_mask_world |= npm
        if modality == "rgb":
            # Distinct bright blue tarp/backpack (anomalous color, NOT a person!)
            obj_col = np.array([0.14, 0.42, 0.90], dtype=np.float32)
            ground[npm] = np.clip(obj_col + rng.normal(0.0, 0.02, size=(int(np.sum(npm)), 3)), 0.0, 1.0)
        else:
            # Hot rock / metallic camp stove (anomalous thermal signature, NOT a person!)
            ground[npm] = np.clip(0.82 + rng.normal(0.0, 0.025, size=int(np.sum(npm))), 0.0, 1.0)

    # Generate 3D foliage occluder mask at canopy plane z = z_c matching target veg_density
    canopy_noise = _smooth_noise(2.6)
    canopy_thr = float(np.quantile(canopy_noise, 1.0 - float(np.clip(veg_density, 0.0, 0.92))))
    canopy_occ = canopy_noise >= canopy_thr
    if modality == "rgb":
        canopy_col = np.zeros((g_res, g_res, 3), dtype=np.float32)
        c_n = _smooth_noise(1.5)
        canopy_col[:, :, 0] = np.clip(0.16 + 0.04 * c_n, 0.05, 0.45)
        canopy_col[:, :, 1] = np.clip(0.31 + 0.06 * c_n, 0.12, 0.60)
        canopy_col[:, :, 2] = np.clip(0.13 + 0.03 * c_n, 0.04, 0.38)
        if illumination == "sunlit":
            canopy_col += 0.05
    else:
        canopy_col = np.clip(0.32 + 0.045 * _smooth_noise(1.8), 0.10, 0.60).astype(np.float32)

    # Render each camera view by ray-casting pixels onto ground plane & canopy plane
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    rx_cam = (xx - K[0, 2]) / K[0, 0]
    ry_cam = (yy - K[1, 2]) / K[1, 1]

    def _sample_world(field: np.ndarray, wx: np.ndarray, wy: np.ndarray, order: int = 1) -> np.ndarray:
        fx = (wx / g_span + 0.5) * (g_res - 1)
        fy = (wy / g_span + 0.5) * (g_res - 1)
        coords = np.stack([fy, fx], axis=0)
        if field.ndim == 2:
            return ndimage.map_coordinates(field.astype(np.float32), coords, order=order, mode="nearest")
        return np.stack(
            [ndimage.map_coordinates(field[:, :, c].astype(np.float32), coords, order=order, mode="nearest") for c in range(field.shape[2])],
            axis=2,
        )

    views: list[np.ndarray] = []
    ref_target_mask = np.zeros((H, W), dtype=bool)
    ref_non_person_mask = np.zeros((H, W), dtype=bool)
    ref_gt_boxes: list[list[float]] = []

    for i, M in enumerate(Ms_true):
        cam_c = av.camera_center_from_m3x4(M)
        wx_g = cam_c[0] + rx_cam * z_g
        wy_g = cam_c[1] + ry_cam * z_g
        wx_c = cam_c[0] + rx_cam * z_c
        wy_c = cam_c[1] + ry_cam * z_c

        img_g = _sample_world(ground, wx_g, wy_g, order=1)
        occ_c = _sample_world(canopy_occ.astype(np.float32), wx_c, wy_c, order=0) > 0.5
        img_c = _sample_world(canopy_col, wx_c, wy_c, order=1)

        if modality == "rgb":
            img = np.where(occ_c[:, :, None], img_c, img_g)
            img = np.clip(img + rng.normal(0.0, 0.015, size=img.shape), 0.0, 1.0).astype(np.float32)
        else:
            img = np.where(occ_c, img_c, img_g)
            img = np.clip(img + rng.normal(0.0, 0.018, size=img.shape), 0.0, 1.0).astype(np.float32)
        views.append(img)

        if i == ref_idx:
            ref_target_mask = _sample_world(person_mask_world.astype(np.float32), wx_g, wy_g, order=0) > 0.5
            ref_non_person_mask = _sample_world(non_person_mask_world.astype(np.float32), wx_g, wy_g, order=0) > 0.5
            for px, py in person_centers_w:
                u0 = (px - 0.55 - cam_c[0]) / z_g * K[0, 0] + K[0, 2]
                u1 = (px + 0.55 - cam_c[0]) / z_g * K[0, 0] + K[0, 2]
                v0 = (py - 0.85 - cam_c[1]) / z_g * K[1, 1] + K[1, 2]
                v1 = (py + 0.85 - cam_c[1]) / z_g * K[1, 1] + K[1, 2]
                ref_gt_boxes.append([float(max(0, u0)), float(max(0, v0)), float(min(W, u1)), float(min(H, v1))])

    return {
        "views": views,
        "Ms_true": Ms_true,
        "Ms_used": Ms_used,
        "K": K,
        "ref_idx": ref_idx,
        "distance_d": z_g,
        "ref_target_mask": ref_target_mask,
        "ref_non_person_mask": ref_non_person_mask,
        "ref_gt_boxes": ref_gt_boxes,
    }


def run_synthetic_saai_benchmark_suite(seed: int = 20261212) -> dict[str, Any]:
    """Run controlled synthetic 3D AOS SAAI diagnostics across density, light, modality & pose error.

    Uses independent calibration and evaluation seeds/sequences so pixel anomaly thresholds are
    selected on calibration scenes only and evaluated on separate evaluation scenes.
    """

    scenarios = [
        # (scenario_key, modality, veg_density, illumination, include_persons, include_non_person, pose_t, pose_deg)
        ("rgb_sparse_shaded", "rgb", 0.30, "shaded", True, True, 0.0, 0.0),
        ("rgb_medium_shaded", "rgb", 0.55, "shaded", True, True, 0.0, 0.0),
        ("rgb_dense_shaded", "rgb", 0.75, "shaded", True, True, 0.0, 0.0),
        ("rgb_dense_sunlit", "rgb", 0.75, "sunlit", True, True, 0.0, 0.0),
        ("rgb_dense_pose_err", "rgb", 0.75, "shaded", True, True, 0.30, 0.7),
        ("rgb_empty_forest", "rgb", 0.65, "sunlit", False, True, 0.0, 0.0),
        ("thermal_sparse_shaded", "thermal", 0.30, "shaded", True, True, 0.0, 0.0),
        ("thermal_medium_shaded", "thermal", 0.55, "shaded", True, True, 0.0, 0.0),
        ("thermal_dense_shaded", "thermal", 0.75, "shaded", True, True, 0.0, 0.0),
        ("thermal_dense_sunlit", "thermal", 0.75, "sunlit", True, True, 0.0, 0.0),
        ("thermal_dense_pose_err", "thermal", 0.75, "shaded", True, True, 0.30, 0.7),
        ("thermal_empty_forest", "thermal", 0.65, "sunlit", False, True, 0.0, 0.0),
    ]
    method_names = [
        "A_single_rx",
        "B_integral_then_rx",
        "C_binary_rx_then_integrate",
        "D_continuous_rx_then_integrate",
        "E_robust_diversity_weighted_saai",
    ]

    # Step 1: Calibrate pixel threshold per (modality, method) on dedicated calibration sequences
    cal_thrs: dict[tuple[str, str], float] = {}
    for modality in ("rgb", "thermal"):
        rx_mode = "rgb_3d" if modality == "rgb" else "thermal_1d_hot"
        cal_maps: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {m: [] for m in method_names}
        for ci, (dens, illum) in enumerate([(0.35, "shaded"), (0.60, "shaded"), (0.72, "sunlit")]):
            rng_c = np.random.default_rng(seed + (1000 if modality == "rgb" else 2000) + ci)
            sc = _render_synthetic_saai_scene(
                rng=rng_c, modality=modality, veg_density=dens, illumination=illum, include_persons=True, include_non_person=True
            )
            res = compute_saai_methods_multiview(
                sc["views"], sc["Ms_used"], sc["K"], ref_local_idx=sc["ref_idx"], distance_d=sc["distance_d"], rx_mode=rx_mode
            )
            for m in method_names:
                cal_maps[m].append((res["maps"][m], sc["ref_target_mask"]))
        for m in method_names:
            best_t, best_f1 = 0.5, -1.0
            for t in np.linspace(0.15, 0.85, 15):
                f1s = []
                for sm, tm in cal_maps[m]:
                    ev = evaluate_pixel_anomaly_map(sm, tm, threshold=float(t))
                    p, r = ev["pixel_precision"], ev["pixel_recall"]
                    f1s.append((2 * p * r / (p + r)) if (p + r) > 1e-9 else 0.0)
                mf1 = float(np.mean(f1s))
                if mf1 > best_f1:
                    best_f1 = mf1
                    best_t = float(t)
            cal_thrs[(modality, m)] = round(best_t, 4)

    # Step 2: Evaluate on independent evaluation seeds (2 seeds per scenario)
    rows: list[dict[str, Any]] = []
    sample_visual: dict[str, Any] | None = None
    for si, (skey, modality, dens, illum, inc_p, inc_np, pt, pdeg) in enumerate(scenarios):
        rx_mode = "rgb_3d" if modality == "rgb" else "thermal_1d_hot"
        per_method_metrics: dict[str, list[dict[str, Any]]] = {m: [] for m in method_names}
        for rep in range(2):
            rng_e = np.random.default_rng(seed + 5000 + si * 31 + rep)
            sc = _render_synthetic_saai_scene(
                rng=rng_e,
                modality=modality,
                veg_density=dens,
                illumination=illum,
                include_persons=inc_p,
                include_non_person=inc_np,
                pose_noise_t=pt,
                pose_noise_deg=pdeg,
            )
            res = compute_saai_methods_multiview(
                sc["views"], sc["Ms_used"], sc["K"], ref_local_idx=sc["ref_idx"], distance_d=sc["distance_d"], rx_mode=rx_mode
            )
            if skey == "rgb_dense_shaded" and rep == 0:
                sample_visual = {
                    "scenario": skey,
                    "single_view": sc["views"][sc["ref_idx"]],
                    "integral_image": res["integral_image"],
                    "maps": res["maps"],
                    "target_mask": sc["ref_target_mask"],
                    "non_person_mask": sc["ref_non_person_mask"],
                }
            for m in method_names:
                ev = evaluate_pixel_anomaly_map(
                    res["maps"][m],
                    sc["ref_target_mask"],
                    non_person_mask=sc["ref_non_person_mask"],
                    threshold=cal_thrs[(modality, m)],
                )
                per_method_metrics[m].append(ev)

        for m in method_names:
            evs = per_method_metrics[m]

            def _nanmean(k: str) -> float | None:
                vs = [e[k] for e in evs if e[k] is not None and math.isfinite(float(e[k]))]
                return round(float(np.mean(vs)), 4) if vs else None

            rows.append(
                {
                    "scenario": skey,
                    "modality": modality,
                    "veg_density": dens,
                    "illumination": illum,
                    "has_persons": inc_p,
                    "has_non_person_anomaly": inc_np,
                    "pose_error_t_m": pt,
                    "pose_error_rot_deg": pdeg,
                    "method": m,
                    "cal_pixel_thr": cal_thrs[(modality, m)],
                    "target_visibility_cnr": _nanmean("target_visibility_cnr"),
                    "pixel_auroc": _nanmean("pixel_auroc"),
                    "pixel_ap": _nanmean("pixel_ap"),
                    "pixel_precision": _nanmean("pixel_precision"),
                    "pixel_recall": _nanmean("pixel_recall"),
                    "bg_anomaly_density": _nanmean("bg_anomaly_density"),
                    "non_person_alert_rate": _nanmean("non_person_alert_rate"),
                    "non_person_mean_score": _nanmean("non_person_mean_score"),
                }
            )

    return {
        "calibration_thresholds": {f"{mod}:{m}": t for (mod, m), t in cal_thrs.items()},
        "rows": rows,
        "sample_visual": sample_visual,
    }


# ---------------------------------------------------------------------------
# 6. Supervised Detector Integration Helpers (Approaches 4–8)
# ---------------------------------------------------------------------------


def extract_saai_proposals(
    saai_map: np.ndarray,
    *,
    image_id: Any,
    prob_thr: float = 0.25,
    min_area: int = 12,
    max_area: int | None = None,
    score_agg: str = "p90",
    pad_px: float = 2.0,
    max_proposals: int = 100,
) -> list[EvaluationPrediction]:
    """Convert a normalized [0, 1] SAAI anomaly map into connected-component bounding box alerts."""

    arr = np.asarray(saai_map, dtype=np.float32)
    H, W = arr.shape[:2]
    bw = arr >= float(prob_thr)
    labeled, n_comp = ndimage.label(bw)
    if n_comp == 0:
        return []
    slices = ndimage.find_objects(labeled)
    preds: list[EvaluationPrediction] = []
    for comp_idx, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sub_mask = labeled[slc] == comp_idx
        area = int(np.sum(sub_mask))
        if area < int(min_area):
            continue
        if max_area is not None and area > int(max_area):
            continue
        sub_vals = arr[slc][sub_mask]
        if score_agg == "max":
            conf = float(np.max(sub_vals))
        elif score_agg == "mean":
            conf = float(np.mean(sub_vals))
        elif score_agg == "p90":
            conf = float(np.percentile(sub_vals, 90))
        else:
            conf = float(np.mean(sub_vals))
        y1 = max(0.0, float(slc[0].start) - float(pad_px))
        y2 = min(float(H), float(slc[0].stop) + float(pad_px))
        x1 = max(0.0, float(slc[1].start) - float(pad_px))
        x2 = min(float(W), float(slc[1].stop) + float(pad_px))
        if x2 > x1 and y2 > y1:
            preds.append(EvaluationPrediction(image_id=image_id, box=[x1, y1, x2, y2], confidence=conf))
    preds.sort(key=lambda p: p.confidence, reverse=True)
    return preds[:max_proposals]


def saai_box_score(saai_map: np.ndarray, bbox_xyxy: Sequence[float], *, agg: str = "p90") -> float:
    """Compute SAAI anomaly support inside a bounding box [x1, y1, x2, y2] in [0, 1]."""

    arr = np.asarray(saai_map, dtype=np.float32)
    H, W = arr.shape[:2]
    x1 = max(0, min(W - 1, int(math.floor(float(bbox_xyxy[0])))))
    y1 = max(0, min(H - 1, int(math.floor(float(bbox_xyxy[1])))))
    x2 = max(x1 + 1, min(W, int(math.ceil(float(bbox_xyxy[2])))))
    y2 = max(y1 + 1, min(H, int(math.ceil(float(bbox_xyxy[3])))))
    patch = arr[y1:y2, x1:x2]
    if patch.size == 0:
        return 0.0
    if agg == "max":
        return float(np.max(patch))
    if agg == "mean":
        return float(np.mean(patch))
    return float(np.percentile(patch, 90))


def apply_saai_confidence_reranking(
    preds: Sequence[EvaluationPrediction],
    saai_map: np.ndarray,
    *,
    alpha: float = 0.15,
    agg: str = "p90",
    boost_only: bool = True,
) -> list[EvaluationPrediction]:
    """Approach 5: SAAI-assisted supervised confidence reranking.

    When ``boost_only=True``, uses ``conf' = conf + alpha * (1 - conf) * saai_score`` so strong
    SAAI corroboration promotes detections while valid low-SAAI people are NEVER dropped or
    penalized below their supervised confidence.
    """

    out: list[EvaluationPrediction] = []
    a = float(np.clip(alpha, 0.0, 1.0))
    for p in preds:
        s_val = float(np.clip(saai_box_score(saai_map, p.box, agg=agg), 0.0, 1.0))
        if boost_only:
            new_conf = float(p.confidence) + a * (1.0 - float(p.confidence)) * s_val
        else:
            new_conf = (1.0 - a) * float(p.confidence) + a * s_val
        out.append(
            EvaluationPrediction(
                image_id=p.image_id,
                box=list(p.box),
                confidence=float(np.clip(new_conf, 0.0, 1.0)),
            )
        )
    out.sort(key=lambda x: x.confidence, reverse=True)
    return out


def apply_saai_candidate_rescue(
    base_preds: Sequence[EvaluationPrediction],
    candidate_pool: Sequence[EvaluationPrediction],
    saai_map: np.ndarray,
    *,
    saai_thr: float = 0.35,
    min_cand_conf: float = 0.25,
    rescue_blend: float = 0.5,
    dedup_iou: float = 0.30,
    agg: str = "p90",
) -> list[EvaluationPrediction]:
    """Approach 6: SAAI-assisted candidate rescue layered non-destructively onto exact MR-25.

    Preserves 100% of ``base_preds`` untouched (never discarding valid low-SAAI detections),
    and rescues non-overlapping supervised candidates from ``candidate_pool`` only when BOTH
    supervised confidence >= ``min_cand_conf`` AND SAAI box support >= ``saai_thr``.
    """

    out = [
        EvaluationPrediction(image_id=p.image_id, box=list(p.box), confidence=float(p.confidence))
        for p in base_preds
    ]
    base_boxes = [p.box for p in out]
    for cand in sorted(candidate_pool, key=lambda c: c.confidence, reverse=True):
        if float(cand.confidence) < float(min_cand_conf):
            continue
        s_val = saai_box_score(saai_map, cand.box, agg=agg)
        if s_val < float(saai_thr):
            continue
        if any(box_iou(cand.box, bb) >= float(dedup_iou) for bb in base_boxes):
            continue
        rescued_conf = float(np.clip((1.0 - rescue_blend) * float(cand.confidence) + rescue_blend * s_val, 0.0, 1.0))
        out.append(EvaluationPrediction(image_id=cand.image_id, box=list(cand.box), confidence=rescued_conf))
        base_boxes.append(list(cand.box))
    out.sort(key=lambda x: x.confidence, reverse=True)
    return out


def verify_saai_proposals_with_supervised(
    saai_proposals: Sequence[EvaluationPrediction],
    supervised_pool: Sequence[EvaluationPrediction],
    *,
    match_iou: float = 0.15,
    saai_weight: float = 0.20,
) -> list[EvaluationPrediction]:
    """Approach 7: SAAI-guided region proposals verified against supervised detections.

    Retains only SAAI proposals corroborated by a supervised detection (IoU >= ``match_iou``),
    scoring each verified box by combining the matching supervised confidence and SAAI score.
    """

    verified: list[EvaluationPrediction] = []
    used_sup: set[int] = set()
    for prop in sorted(saai_proposals, key=lambda p: p.confidence, reverse=True):
        best_j = -1
        best_score = -1.0
        for j, sup in enumerate(supervised_pool):
            if j in used_sup:
                continue
            iou = box_iou(prop.box, sup.box)
            if iou >= float(match_iou):
                if float(sup.confidence) > best_score:
                    best_score = float(sup.confidence)
                    best_j = j
        if best_j >= 0:
            used_sup.add(best_j)
            sup = supervised_pool[best_j]
            comb_conf = float(np.clip((1.0 - saai_weight) * float(sup.confidence) + saai_weight * float(prop.confidence), 0.0, 1.0))
            verified.append(EvaluationPrediction(image_id=sup.image_id, box=list(sup.box), confidence=comb_conf))
    verified.sort(key=lambda x: x.confidence, reverse=True)
    return verified


def select_saai_guided_tiles(
    anomaly_map: np.ndarray,
    tiles: Sequence[tuple[int, int, int, int]],
    *,
    top_k: int,
    score_agg: str = "p95",
    min_tile_score: float = 0.0,
) -> tuple[list[int], list[float]]:
    """Approach 8: Route only the top-k anomaly-active SAHI tiles to the heavy detector.

    Args:
        anomaly_map: Normalized 2D anomaly map in native image resolution ``(H, W)``.
        tiles: List of ``(x0, y0, x1, y1)`` pixel tile bounds.
        top_k: Maximum number of tiles to execute (bounded by ``len(tiles)``).
        score_agg: ``"max"``, ``"p95"``, or ``"mean"`` tile anomaly score.
        min_tile_score: Minimum anomaly score required to run a tile (0.0 runs exact top-k).

    Returns:
        ``(selected_tile_indices_sorted_by_score, all_tile_scores)``
    """

    arr = np.asarray(anomaly_map, dtype=np.float32)
    H, W = arr.shape[:2]
    scores: list[float] = []
    for x0, y0, x1, y1 in tiles:
        cx0 = max(0, min(W - 1, int(x0)))
        cy0 = max(0, min(H - 1, int(y0)))
        cx1 = max(cx0 + 1, min(W, int(x1)))
        cy1 = max(cy0 + 1, min(H, int(y1)))
        patch = arr[cy0:cy1, cx0:cx1]
        if patch.size == 0:
            scores.append(0.0)
        elif score_agg == "max":
            scores.append(float(np.max(patch)))
        elif score_agg == "mean":
            scores.append(float(np.mean(patch)))
        else:
            scores.append(float(np.percentile(patch, 95)))

    k = max(0, min(int(top_k), len(tiles)))
    ranked = sorted(range(len(tiles)), key=lambda i: scores[i], reverse=True)
    selected = [i for i in ranked[:k] if scores[i] >= float(min_tile_score)]
    return selected, scores
