"""Pure-NumPy statistical uncertainty and feature-representation helpers for Stage 11.3.

Shared by ``scripts/run_stage11_3_vitl_web_comparison.py`` and offline CPU regression tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Exact rank-based AUROC (Mann-Whitney U) handling ties via average ranks."""

    y = np.asarray(labels, dtype=np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    s_sorted = s[order]
    ranks = np.empty_like(s_sorted, dtype=np.float64)
    i = 0
    n = len(s_sorted)
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j
    orig_ranks = np.empty_like(ranks)
    orig_ranks[order] = ranks
    pos_rank_sum = float(orig_ranks[y == 1].sum())
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def linear_cka(features_x: np.ndarray, features_y: np.ndarray) -> float:
    """Unbiased-free centered linear CKA (Kornblith et al., 2019) between ``(N, D1)`` and ``(N, D2)``."""

    x = np.asarray(features_x, dtype=np.float64)
    y = np.asarray(features_y, dtype=np.float64)
    if x.ndim != 2 or y.ndim != 2 or x.shape[0] != y.shape[0]:
        raise ValueError(f"Expected matching 2D matrices, got {x.shape} and {y.shape}")
    if x.shape[0] < 2:
        return float("nan")
    xc = x - x.mean(axis=0, keepdims=True)
    yc = y - y.mean(axis=0, keepdims=True)
    # Gram-free formulation O(N * D1 * D2) when D small or O(N^2 * D) via Xc^T Yc
    cross = xc.T @ yc
    num = float(np.sum(cross * cross))
    xx = xc.T @ xc
    yy = yc.T @ yc
    denom = float(np.sqrt(np.sum(xx * xx) * np.sum(yy * yy)))
    if denom <= 1e-18:
        return 0.0
    return float(num / denom)


def mean_cosine_similarity_matched(features_a: np.ndarray, features_b: np.ndarray) -> float:
    """Mean row-wise cosine similarity between matching ``(N, D)`` feature matrices."""

    a = np.asarray(features_a, dtype=np.float64)
    b = np.asarray(features_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 2 or a.shape[0] == 0:
        raise ValueError(f"Expected non-empty matching 2D shapes, got {a.shape} and {b.shape}")
    an = np.linalg.norm(a, axis=1).clip(min=1e-12)
    bn = np.linalg.norm(b, axis=1).clip(min=1e-12)
    return float(np.mean(np.sum(a * b, axis=1) / (an * bn)))


def patch_person_background_separation(
    feats: np.ndarray,
    fg_mask: np.ndarray,
) -> dict[str, float]:
    """Compute cosine-centroid separation & AUROC between foreground and background patch tokens.

    Parameters
    ----------
    feats:
        Float array of shape ``(N_patches, D)``.
    fg_mask:
        Boolean array of shape ``(N_patches,)`` marking GT-person patches.
    """

    f = np.asarray(feats, dtype=np.float64)
    m = np.asarray(fg_mask, dtype=bool).ravel()
    if f.ndim != 2 or f.shape[0] != m.shape[0]:
        raise ValueError(f"Shape mismatch: feats={f.shape}, fg_mask={m.shape}")
    n_fg = int(m.sum())
    n_bg = int((~m).sum())
    if n_fg == 0 or n_bg == 0:
        return {
            "n_fg_patches": float(n_fg),
            "n_bg_patches": float(n_bg),
            "fg_bg_centroid_cos_dist": float("nan"),
            "centroid_auroc": float("nan"),
            "fg_mean_norm": float(np.linalg.norm(f[m], axis=1).mean()) if n_fg else float("nan"),
            "bg_mean_norm": float(np.linalg.norm(f[~m], axis=1).mean()) if n_bg else float("nan"),
        }
    norms = np.linalg.norm(f, axis=1, keepdims=True).clip(min=1e-12)
    f_unit = f / norms
    mu_fg = f_unit[m].mean(axis=0)
    mu_bg = f_unit[~m].mean(axis=0)
    mu_fg_u = mu_fg / max(float(np.linalg.norm(mu_fg)), 1e-12)
    mu_bg_u = mu_bg / max(float(np.linalg.norm(mu_bg)), 1e-12)
    centroid_cos_dist = 1.0 - float(np.dot(mu_fg_u, mu_bg_u))
    # Linear direction separating foreground vs background centroids (descriptive only)
    direction = mu_fg_u - mu_bg_u
    d_norm = float(np.linalg.norm(direction))
    if d_norm > 1e-12:
        scores = f_unit @ (direction / d_norm)
        auroc = compute_binary_auroc(m.astype(np.int64), scores)
    else:
        auroc = 0.5
    return {
        "n_fg_patches": float(n_fg),
        "n_bg_patches": float(n_bg),
        "fg_bg_centroid_cos_dist": float(centroid_cos_dist),
        "centroid_auroc": float(auroc),
        "fg_mean_norm": float(norms[m].mean()),
        "bg_mean_norm": float(norms[~m].mean()),
    }


def paired_ratio_bootstrap_ci(
    tp_a: np.ndarray,
    gt_a: np.ndarray,
    tp_b: np.ndarray,
    gt_b: np.ndarray,
    *,
    num_resamples: int = 2000,
    seed: int = 20261223,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic paired bootstrap 95% CI for ``rate(B) - rate(A)`` across units/clusters.

    For recall: ``tp_*`` = TP count per unit, ``gt_*`` = GT count per unit.
    For FP/image: ``tp_*`` = FP count per unit, ``gt_*`` = image count per unit.
    """

    ta = np.asarray(tp_a, dtype=np.float64).ravel()
    ga = np.asarray(gt_a, dtype=np.float64).ravel()
    tb = np.asarray(tp_b, dtype=np.float64).ravel()
    gb = np.asarray(gt_b, dtype=np.float64).ravel()
    n = len(ta)
    if not (len(ga) == n and len(tb) == n and len(gb) == n) or n == 0:
        raise ValueError("All paired bootstrap arrays must have equal non-zero length")

    obs_a = float(ta.sum() / max(ga.sum(), 1e-12))
    obs_b = float(tb.sum() / max(gb.sum(), 1e-12))
    obs_delta = obs_b - obs_a

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    num_a = ta[idx].sum(axis=1)
    den_a = ga[idx].sum(axis=1)
    num_b = tb[idx].sum(axis=1)
    den_b = gb[idx].sum(axis=1)
    valid = (den_a > 0) & (den_b > 0)
    deltas = (num_b[valid] / den_b[valid]) - (num_a[valid] / den_a[valid])

    lo = float(np.quantile(deltas, alpha / 2.0))
    hi = float(np.quantile(deltas, 1.0 - alpha / 2.0))
    p_two = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    return {
        "n_units": int(n),
        "num_resamples": int(num_resamples),
        "rate_a": round(obs_a, 5),
        "rate_b": round(obs_b, 5),
        "delta_b_minus_a": round(obs_delta, 5),
        "ci_low": round(lo, 5),
        "ci_high": round(hi, 5),
        "p_two_sided_approx": round(min(1.0, p_two), 5),
    }


def paired_f1_bootstrap_ci(
    tp_a: np.ndarray,
    fp_a: np.ndarray,
    fn_a: np.ndarray,
    tp_b: np.ndarray,
    fp_b: np.ndarray,
    fn_b: np.ndarray,
    *,
    num_resamples: int = 2000,
    seed: int = 20261223,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Deterministic paired bootstrap 95% CI for ``F1(B) - F1(A)`` across images/clusters."""

    tpa, fpa, fna = (np.asarray(v, dtype=np.float64).ravel() for v in (tp_a, fp_a, fn_a))
    tpb, fpb, fnb = (np.asarray(v, dtype=np.float64).ravel() for v in (tp_b, fp_b, fn_b))
    n = len(tpa)
    obs_a = float((2.0 * tpa.sum()) / max(2.0 * tpa.sum() + fpa.sum() + fna.sum(), 1e-12))
    obs_b = float((2.0 * tpb.sum()) / max(2.0 * tpb.sum() + fpb.sum() + fnb.sum(), 1e-12))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(num_resamples, n))
    fa = (2.0 * tpa[idx].sum(axis=1)) / np.maximum(
        2.0 * tpa[idx].sum(axis=1) + fpa[idx].sum(axis=1) + fna[idx].sum(axis=1), 1e-12
    )
    fb = (2.0 * tpb[idx].sum(axis=1)) / np.maximum(
        2.0 * tpb[idx].sum(axis=1) + fpb[idx].sum(axis=1) + fnb[idx].sum(axis=1), 1e-12
    )
    deltas = fb - fa
    return {
        "n_units": int(n),
        "num_resamples": int(num_resamples),
        "rate_a": round(obs_a, 5),
        "rate_b": round(obs_b, 5),
        "delta_b_minus_a": round(obs_b - obs_a, 5),
        "ci_low": round(float(np.quantile(deltas, alpha / 2.0)), 5),
        "ci_high": round(float(np.quantile(deltas, 1.0 - alpha / 2.0)), 5),
        "p_two_sided_approx": round(
            min(1.0, float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))), 5
        ),
    }
