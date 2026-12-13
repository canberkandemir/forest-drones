"""MR-28: Simultaneous Multi-View and Multi-Modal RGB-Thermal Fusion.

Combines Exact Canonical MR-25 (unmodified) with MR-07 multimodal RGB-thermal
fusion across three distinct processing orders:
  - Pipeline 1 (MM -> MV): Per-viewpoint MR-07 fusion -> planar SFP projection
    -> box-level geometric multi-view consensus (explicitly distinct from
    canonical probability-map MR-25).
  - Pipeline 2 (MV -> MM, primary candidate): Unmodified Exact Canonical MR-25
    thermal branch + separate RGB branches (P2a geometric multi-view RGB and
    P2b exact matched AOS RGB integral) -> cross-modal fusion (thermal-preserving
    localization refinement, thermal-primary rescue, alignment-tolerant WBF).
  - Pipeline 3 (Joint MV + MM): Simultaneous projection of all calibrated RGB
    and thermal source-view detections into the shared reference frame with
    physical viewpoint-ID deduplication (never double-counting co-located
    RGB+Thermal frames from the same drone position).

Also provides deterministic viewpoint-selection policies (random, baseline_diverse,
MR-22 D_geom_coverage), exact matched AOS RGB integral rendering, and MR-28
complementarity / localization-vs-recovery decomposition.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from . import aos_visibility as av
from .detection import box_iou
from .evaluation import EvaluationGroundTruth, EvaluationPrediction, _match_predictions_at_iou
from .mr07_multimodal_fusion import (
    assert_mr07_split_allowed,
    fuse_multimodal_frame,
    match_cross_modal_detections,
)
from .mr25_multiview_fusion import (
    ProjectedDetection,
    fuse_projected_detections,
    project_multiview_detections,
)


def assert_mr28_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard split-isolation guard blocking protected TEST partitions and AOS TEST scenes."""

    assert_mr07_split_allowed(split_name, scene)


# ---------------------------------------------------------------------------
# 1. Unmodified Exact Canonical MR-25 Wrapper
# ---------------------------------------------------------------------------


def run_canonical_mr25_exact(
    per_view_preds: dict[int, list[EvaluationPrediction]],
    *,
    view_indices: Sequence[int],
    extrinsics_m3x4: np.ndarray,
    ref_index: int,
    K: np.ndarray,
    distance_d: float,
    tilt_x_deg: float,
    tilt_y_deg: float,
    image_id: str,
    source_conf_floor: float,
    single_view_rescue_conf: float | None,
    projection_mode: str = "center_scale",
    method: str = "F_mv_consensus",
    assoc_iou: float = 0.25,
    center_dist_px: float = 18.0,
    baseline_length_scale: float = 0.65,
    min_distinct_views: int = 2,
) -> tuple[list[EvaluationPrediction], list[ProjectedDetection], dict[str, Any]]:
    """Run canonical MR-25 projection + consensus verbatim without modifying MR-25."""

    projected = project_multiview_detections(
        per_view_preds=per_view_preds,
        view_indices=view_indices,
        extrinsics_m3x4=extrinsics_m3x4,
        ref_index=ref_index,
        K=K,
        distance_d=distance_d,
        tilt_x_deg=tilt_x_deg,
        tilt_y_deg=tilt_y_deg,
        projection_mode=projection_mode,
        source_conf_floor=source_conf_floor,
    )
    fused, diag = fuse_projected_detections(
        projected,
        image_id=image_id,
        method=method,
        all_view_indices=view_indices,
        extrinsics_m3x4=extrinsics_m3x4,
        ref_index=ref_index,
        K=K,
        distance_d=distance_d,
        tilt_x_deg=tilt_x_deg,
        tilt_y_deg=tilt_y_deg,
        assoc_iou=assoc_iou,
        center_dist_px=center_dist_px,
        baseline_length_scale=baseline_length_scale,
        min_distinct_views=min_distinct_views,
        single_view_rescue_conf=single_view_rescue_conf,
    )
    return fused, projected, diag


# ---------------------------------------------------------------------------
# 2. Exact Matched AOS RGB Integral Rendering (Same N Views & Focal Plane)
# ---------------------------------------------------------------------------


def render_matched_rgb_integral_frame(
    rgb_frames_u8: Sequence[np.ndarray],
    extrinsics_m3x4: np.ndarray,
    ref_local_idx: int,
    K: np.ndarray,
    *,
    distance_d: float,
    tilt_x_deg: float,
    tilt_y_deg: float,
    device: torch.device,
) -> np.ndarray:
    """Render an exact ``512x512x3`` AOS RGB integral image onto the reference viewpoint.

    Integrates each RGB channel independently through the exact planar homography
    renderer in ``forestpersons.aos_visibility`` using identical camera poses and
    focal plane ``(distance_d, tilt_x_deg, tilt_y_deg)``, guaranteeing ``0.00 px``
    geometric coordinate correspondence with the verified reference viewpoint GTs.
    """

    arr = np.stack([np.asarray(im, dtype=np.float32) / 255.0 for im in rgb_frames_u8], axis=0)  # (N, H, W, 3)
    Ms = np.asarray(extrinsics_m3x4, dtype=np.float64)
    virtual_m = Ms[int(ref_local_idx)]
    chans: list[np.ndarray] = []
    for c in range(3):
        renderer = av.PlanarAOSRenderer(arr[:, :, :, c], Ms, K, device=device)
        integ, _, _ = renderer.render(
            virtual_m,
            distance_d=float(distance_d),
            tilt_x_deg=float(tilt_x_deg),
            tilt_y_deg=float(tilt_y_deg),
        )
        chans.append(np.clip(np.asarray(integ, dtype=np.float32), 0.0, 1.0))
    rgb_f = np.stack(chans, axis=-1)
    return np.clip(np.round(rgb_f * 255.0), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------------
# 3. Viewpoint Selection Policies (Random, Baseline-Diverse, MR-22 D_geom_coverage)
# ---------------------------------------------------------------------------


def select_viewpoint_subset(
    view_indices: Sequence[int],
    extrinsics_m3x4: np.ndarray,
    ref_idx: int,
    k: int,
    *,
    policy: str = "baseline_diverse",
    seed: int = 20261213,
) -> tuple[list[int], np.ndarray]:
    """Select ``k`` camera indices (always including ``ref_idx``) from the ``N=16`` pool.

    Policies:
      - ``random``: Uniform random subset without replacement (seeded), always keeping ``ref_idx``.
      - ``baseline_diverse``: Greedy farthest-point sampling in 3D camera-center space maximizing
        minimum pairwise Euclidean baseline from already-selected cameras.
      - ``D_geom_coverage``: MR-22 geometric viewing-ray diversity maximizing combined radial
        baseline spread and azimuthal angular coverage around the reference camera center.
    """

    vids = [int(v) for v in view_indices]
    Ms = np.asarray(extrinsics_m3x4, dtype=np.float64)
    n = len(vids)
    k_eff = max(1, min(int(k), n))
    ref_pos = vids.index(int(ref_idx))

    use_global = len(Ms) > n and max(vids) < len(Ms)
    if k_eff == n:
        return vids, Ms
    if k_eff == 1:
        return [vids[ref_pos]], (Ms if use_global else Ms[ref_pos : ref_pos + 1])

    # Support BOTH full-scene extrinsics indexed by global view_indices (len(Ms) > n) and pre-sliced (len(Ms) == n)
    if use_global:
        centers = np.stack([av.camera_center_from_m3x4(Ms[vi]) for vi in vids], axis=0)
    else:
        centers = np.stack([av.camera_center_from_m3x4(Ms[i]) for i in range(n)], axis=0)

    if policy == "random":
        rng = np.random.default_rng(seed)
        others = [i for i in range(n) if i != ref_pos]
        picked = [ref_pos] + sorted(rng.choice(others, size=k_eff - 1, replace=False).tolist())
    elif policy == "baseline_diverse":
        picked = [ref_pos]
        remaining = set(range(n)) - {ref_pos}
        while len(picked) < k_eff and remaining:
            best_i = max(
                sorted(remaining),
                key=lambda i: min(float(np.linalg.norm(centers[i] - centers[p])) for p in picked),
            )
            picked.append(best_i)
            remaining.remove(best_i)
    elif policy == "D_geom_coverage":
        # Maximize combined normalized baseline separation + azimuthal ray-angle spread around ref center
        rel = centers - centers[ref_pos : ref_pos + 1]
        radii = np.linalg.norm(rel[:, :2], axis=1)
        max_r = max(float(np.max(radii)), 1e-6)
        angles = np.arctan2(rel[:, 1], rel[:, 0])

        picked = [ref_pos]
        remaining = set(range(n)) - {ref_pos}
        picked_angles: list[float] = []
        while len(picked) < k_eff and remaining:
            best_i = None
            best_score = -1.0
            for i in sorted(remaining):
                min_dist = min(float(np.linalg.norm(centers[i] - centers[p])) for p in picked) / max_r
                if not picked_angles:
                    ang_gain = 1.0
                else:
                    # Circular minimum angular separation normalized by pi
                    diffs = [abs(math.atan2(math.sin(angles[i] - a), math.cos(angles[i] - a))) for a in picked_angles]
                    ang_gain = min(diffs) / math.pi
                rad_bonus = 0.25 * (radii[i] / max_r)
                sc = 0.55 * min_dist + 0.45 * ang_gain + rad_bonus
                if sc > best_score:
                    best_score = sc
                    best_i = i
            assert best_i is not None
            picked.append(best_i)
            picked_angles.append(float(angles[best_i]))
            remaining.remove(best_i)
    else:
        raise ValueError(f"Unknown viewpoint selection policy: {policy}")

    picked = sorted(picked)
    sub_vids = [vids[i] for i in picked]
    if len(Ms) > n and max(vids) < len(Ms):
        return sub_vids, Ms
    return sub_vids, Ms[picked]


# ---------------------------------------------------------------------------
# 4. Pipeline 2 Final Cross-Modal Fusion Variants (Including Thermal-Preserving Loc Refine)
# ---------------------------------------------------------------------------


def _weighted_box(b1: Sequence[float], b2: Sequence[float], w1: float, w2: float) -> list[float]:
    tot = max(float(w1) + float(w2), 1e-8)
    return [(float(w1) * float(b1[k]) + float(w2) * float(b2[k])) / tot for k in range(4)]


def fuse_mv_thermal_with_rgb_branch(
    th_mv_dets: Sequence[dict[str, Any]],
    rgb_branch_dets: Sequence[dict[str, Any]],
    variant: str,
    *,
    w_th: float = 0.80,
    loc_w_th: float = 0.55,
    iou_match: float = 0.15,
    center_tol_px: float = 18.0,
    rgb_rescue_floor: float = 0.55,
    rgb_rescue_scale: float = 0.70,
) -> list[dict[str, Any]]:
    """Fuse unmodified Exact Canonical MR-25 thermal outputs with an aligned RGB branch.

    Controlled variants (Section 9):
      - ``th_conf_unchanged_rgb_loc_refine``: Preserves MR-25 thermal confidence 100%
        unchanged (zero risk to MR-25 recall or empty-scene FP!), refining ONLY box
        coordinates when an RGB detection matches within ``IoU>=iou_match`` or
        ``dist<=center_tol_px`` using ``loc_w_th`` / ``(1-loc_w_th)`` weighting.
      - ``rgb_rescue_only``: Keeps MR-25 thermal boxes & confidences untouched; appends
        unmatched high-confidence calibrated RGB detections above ``rgb_rescue_floor``.
      - ``rgb_loc_refine_plus_rescue``: Preserves MR-25 thermal confidence, refines matched
        boxes via alignment-tolerant WBF, AND appends high-confidence unmatched RGB rescues.
      - ``F_th_primary_rgb_rescue``: MR-07 thermal-primary fusion (monotone boost on agreement,
        preserves unmatched thermal, conservative RGB rescue).
      - ``E_wbf_align_tol``: MR-07 alignment-tolerant WBF with cross-modal confidence fusion.
      - ``conf_weighted_cross_modal``: Independently calibrated weighted score + reliability WBF.
      - ``strict_and_agree``: Negative/control requiring strict ``IoU>=0.25`` cross-modal match.
      - ``simple_union_nms``: Negative/control pooling thermal + RGB with NMS (`IoU=0.50`).
    """

    th_list = list(th_mv_dets)
    rgb_list = list(rgb_branch_dets)

    if variant in ("F_th_primary_rgb_rescue", "E_wbf_align_tol"):
        return fuse_multimodal_frame(
            th_list,
            rgb_list,
            variant,
            w_th=w_th,
            loc_rel_th=loc_w_th,
            iou_match=iou_match,
            center_tol_px=center_tol_px,
            rgb_rescue_floor=rgb_rescue_floor,
        )
    if variant == "strict_and_agree":
        return fuse_multimodal_frame(th_list, rgb_list, "C_agree_iou_strict", iou_match=0.25)
    if variant == "simple_union_nms":
        return fuse_multimodal_frame(th_list, rgb_list, "B_union_nms")

    matched, un_th, un_rgb = match_cross_modal_detections(
        th_list,
        rgb_list,
        iou_thr=iou_match,
        max_center_dist_px=center_tol_px,
    )

    out: list[dict[str, Any]] = []
    if variant == "th_conf_unchanged_rgb_loc_refine":
        for i, j, _, _ in matched:
            pt, pr = float(th_list[i]["confidence"]), float(rgb_list[j]["confidence"])
            # Confidence strictly preserved = pt (100% identical ranking & empty-scene FP as MR-25!)
            box = _weighted_box(th_list[i]["box"], rgb_list[j]["box"], loc_w_th, 1.0 - loc_w_th)
            out.append({"box": box, "confidence": pt, "source": "both_loc_refined", "rgb_conf": pr})
        for i in un_th:
            out.append({"box": list(th_list[i]["box"]), "confidence": float(th_list[i]["confidence"]), "source": "thermal_only"})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    if variant == "rgb_rescue_only":
        for d in th_list:
            out.append({"box": list(d["box"]), "confidence": float(d["confidence"]), "source": "thermal_exact"})
        for j in un_rgb:
            pr = float(rgb_list[j]["confidence"])
            if pr >= rgb_rescue_floor:
                out.append({"box": list(rgb_list[j]["box"]), "confidence": float(np.clip(pr * rgb_rescue_scale, 0.0, 0.999)), "source": "rgb_rescue"})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    if variant == "rgb_loc_refine_plus_rescue":
        for i, j, _, _ in matched:
            pt, pr = float(th_list[i]["confidence"]), float(rgb_list[j]["confidence"])
            box = _weighted_box(th_list[i]["box"], rgb_list[j]["box"], loc_w_th, 1.0 - loc_w_th)
            out.append({"box": box, "confidence": pt, "source": "both_loc_refined", "rgb_conf": pr})
        for i in un_th:
            out.append({"box": list(th_list[i]["box"]), "confidence": float(th_list[i]["confidence"]), "source": "thermal_only"})
        for j in un_rgb:
            pr = float(rgb_list[j]["confidence"])
            if pr >= rgb_rescue_floor:
                out.append({"box": list(rgb_list[j]["box"]), "confidence": float(np.clip(pr * rgb_rescue_scale, 0.0, 0.999)), "source": "rgb_rescue"})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    if variant == "conf_weighted_cross_modal":
        for i, j, _, _ in matched:
            pt, pr = float(th_list[i]["confidence"]), float(rgb_list[j]["confidence"])
            box = _weighted_box(th_list[i]["box"], rgb_list[j]["box"], loc_w_th * max(pt, 1e-4), (1.0 - loc_w_th) * max(pr, 1e-4))
            sc = float(np.clip(w_th * pt + (1.0 - w_th) * pr, 0.0, 1.0))
            out.append({"box": box, "confidence": sc, "source": "both"})
        for i in un_th:
            out.append({"box": list(th_list[i]["box"]), "confidence": float(np.clip(w_th * float(th_list[i]["confidence"]), 0.0, 1.0)), "source": "thermal_only"})
        for j in un_rgb:
            pr = float(rgb_list[j]["confidence"])
            out.append({"box": list(rgb_list[j]["box"]), "confidence": float(np.clip((1.0 - w_th) * pr, 0.0, 1.0)), "source": "rgb_only"})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    raise ValueError(f"Unknown MR-28 Pipeline 2 fusion variant: {variant}")


# ---------------------------------------------------------------------------
# 5. Pipeline 3 — Joint Geometric Multi-View + Multi-Modal Fusion (Zero Double-Counting)
# ---------------------------------------------------------------------------


def run_pipeline3_joint_mv_mm(
    th_projected: Sequence[ProjectedDetection],
    rgb_projected: Sequence[ProjectedDetection],
    *,
    view_indices: Sequence[int],
    extrinsics_m3x4: np.ndarray,
    ref_index: int,
    image_id: str,
    assoc_iou: float = 0.20,
    center_dist_px: float = 18.0,
    baseline_length_scale: float = 0.65,
    min_distinct_views: int = 2,
    thermal_rescue_conf: float = 0.995,
    rgb_box_weight: float = 0.35,
    rgb_score_bonus: float = 0.04,
    rgb_only_weight: float = 0.45,
) -> list[EvaluationPrediction]:
    """Joint geometric clustering of calibrated thermal + RGB projected observations.

    Key physical safeguard (Section 8):
      - Every projected detection carries its physical drone ``view_idx`` and ``modality``.
      - Baseline-diversity effective support ``N_eff`` is computed strictly over **unique
        physical drone camera positions** (co-located RGB + Thermal frames from the SAME
        ``view_idx`` count as ``1`` physical viewpoint, NEVER ``2``!).
      - Thermal-only clusters are fully preserved under vegetation (no mandatory RGB presence).
      - RGB observations in a thermal-supported cluster refine box geometry via modality-
        weighted coordinates and provide a bounded cross-modal confirmation bonus.
    """

    use_global = len(extrinsics_m3x4) > len(view_indices) and max(int(v) for v in view_indices) < len(extrinsics_m3x4)
    centers = {
        int(vi): av.camera_center_from_m3x4(extrinsics_m3x4[int(vi) if use_global else idx])
        for idx, vi in enumerate(view_indices)
    }
    ref_center = centers[int(ref_index)]

    # Tag every item with modality; sort thermal-first by confidence so thermal anchors clusters cleanly
    items: list[tuple[str, ProjectedDetection]] = [("thermal", p) for p in th_projected] + [("rgb", p) for p in rgb_projected]
    items.sort(key=lambda it: (1 if it[0] == "thermal" else 0, float(it[1].confidence)), reverse=True)

    clusters: list[list[tuple[str, ProjectedDetection]]] = []
    cluster_reps: list[list[float]] = []

    for mod, det in items:
        db = [float(v) for v in det.box_ref]
        dcx, dcy = 0.5 * (db[0] + db[2]), 0.5 * (db[1] + db[3])
        best_c = -1
        best_key = -1.0
        for ci, rep in enumerate(cluster_reps):
            iou = float(box_iou(db, rep))
            rcx, rcy = 0.5 * (rep[0] + rep[2]), 0.5 * (rep[1] + rep[3])
            dist = math.hypot(dcx - rcx, dcy - rcy)
            if iou >= assoc_iou or dist <= center_dist_px:
                rk = iou + 0.05 * max(0.0, 1.0 - dist / max(center_dist_px, 1.0))
                if rk > best_key:
                    best_key = rk
                    best_c = ci
        if best_c >= 0:
            clusters[best_c].append((mod, det))
            # Update thermal-anchored representative box gently
            th_members = [d for m, d in clusters[best_c] if m == "thermal"]
            if th_members:
                ws = np.array([max(float(d.confidence), 1e-4) for d in th_members], dtype=np.float64)
                bs = np.array([d.box_ref for d in th_members], dtype=np.float64)
                cluster_reps[best_c] = (bs * ws[:, None]).sum(axis=0).tolist()
                cluster_reps[best_c] = [v / float(ws.sum()) for v in cluster_reps[best_c]]
        else:
            clusters.append([(mod, det)])
            cluster_reps.append(db)

    def _effective_physical_views(vids: Sequence[int]) -> float:
        uniq = sorted(set(int(v) for v in vids if int(v) in centers))
        if not uniq:
            return 0.0
        if len(uniq) == 1:
            return 1.0
        pts = np.stack([centers[v] for v in uniq], axis=0)
        dmat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        K_mat = np.exp(-0.5 * (dmat / max(baseline_length_scale, 1e-4)) ** 2)
        weights = 1.0 / np.maximum(K_mat.sum(axis=1), 1.0)
        return float(weights.sum())

    # Max effective physical support across all N camera positions
    n_eff_all = max(_effective_physical_views(view_indices), 1.0)

    out: list[EvaluationPrediction] = []
    for cl in clusters:
        th_m = [d for m, d in cl if m == "thermal"]
        rgb_m = [d for m, d in cl if m == "rgb"]
        uniq_phys_views = sorted(set(int(d.view_index) for _, d in cl))
        uniq_th_views = sorted(set(int(d.view_index) for d in th_m))
        n_eff_phys = _effective_physical_views(uniq_phys_views)

        if th_m:
            max_th_conf = max(float(d.confidence) for d in th_m)
            # Keep if multi-view supported OR high-confidence thermal single-view rescue
            if len(uniq_th_views) < min_distinct_views and max_th_conf < thermal_rescue_conf:
                continue
            # Thermal mean box weighted by confidence
            w_t = np.array([max(float(d.confidence), 1e-4) for d in th_m], dtype=np.float64)
            b_t = (np.array([d.box_ref for d in th_m], dtype=np.float64) * w_t[:, None]).sum(axis=0) / float(w_t.sum())

            # Base MR-25-compatible thermal consensus score
            n_eff_th = _effective_physical_views(uniq_th_views)
            mean_th = float(np.mean([float(d.confidence) for d in th_m]))
            support_factor = min(1.0, n_eff_th / max(min(float(min_distinct_views) + 1.0, n_eff_all), 1.0))
            base_score = max(mean_th * (0.65 + 0.35 * support_factor), max_th_conf if max_th_conf >= thermal_rescue_conf else 0.0)

            if rgb_m:
                w_r = np.array([max(float(d.confidence), 1e-4) for d in rgb_m], dtype=np.float64)
                b_r = (np.array([d.box_ref for d in rgb_m], dtype=np.float64) * w_r[:, None]).sum(axis=0) / float(w_r.sum())
                box_final = _weighted_box(b_t.tolist(), b_r.tolist(), 1.0 - rgb_box_weight, rgb_box_weight)
                # Bounded cross-modal confirmation bonus (respects physical view deduplication)
                mean_rgb = float(np.mean([float(d.confidence) for d in rgb_m]))
                score_final = float(np.clip(base_score + rgb_score_bonus * (1.0 - base_score) * mean_rgb, 0.0, 1.0))
            else:
                box_final = b_t.tolist()
                score_final = float(np.clip(base_score, 0.0, 1.0))
            out.append(EvaluationPrediction(image_id, box_final, score_final))
        else:
            # Pure RGB-only multi-view cluster: require strict multi-view support & discount conservatively
            if len(uniq_phys_views) < max(min_distinct_views, 2):
                continue
            w_r = np.array([max(float(d.confidence), 1e-4) for d in rgb_m], dtype=np.float64)
            b_r = (np.array([d.box_ref for d in rgb_m], dtype=np.float64) * w_r[:, None]).sum(axis=0) / float(w_r.sum())
            mean_rgb = float(np.mean([float(d.confidence) for d in rgb_m]))
            support_factor = min(1.0, n_eff_phys / max(min(3.0, n_eff_all), 1.0))
            score_final = float(np.clip(rgb_only_weight * mean_rgb * (0.65 + 0.35 * support_factor), 0.0, 0.99))
            out.append(EvaluationPrediction(image_id, b_r.tolist(), score_final))

    out.sort(key=lambda p: p.confidence, reverse=True)
    return out[:100]


# ---------------------------------------------------------------------------
# 6. MR-28 Complementarity, Multi-View vs Multi-Modal Recovery & IoU Crossing Analysis
# ---------------------------------------------------------------------------


def analyze_mr28_complementarity(
    *,
    single_th_op: Mapping[str, Sequence[dict[str, Any]]],
    mv_th_mr25_op: Mapping[str, Sequence[dict[str, Any]]],
    rgb_branch_op: Mapping[str, Sequence[dict[str, Any]]],
    single_mm_op: Mapping[str, Sequence[dict[str, Any]]],
    mv_mm_op: Mapping[str, Sequence[dict[str, Any]]],
    gts_by_img: Mapping[str, Sequence[EvaluationGroundTruth]],
    image_ids: Sequence[str],
) -> dict[str, Any]:
    """Quantify MR-28 person-level recovery vs localization-threshold crossings."""

    def _hit_iou_map(preds_map: Mapping[str, Sequence[dict[str, Any]]], img_id: str, gts: list[EvaluationGroundTruth], iou_thr: float) -> tuple[dict[int, float], int]:
        ev_p = [EvaluationPrediction(img_id, list(d["box"]), float(d["confidence"])) for d in preds_map.get(img_id, [])]
        ms = _match_predictions_at_iou(gts, ev_p, iou_thr)
        hits: dict[int, float] = {}
        fp_c = 0
        for _, mgt, iou in ms:
            if mgt is not None:
                hits[int(mgt.annotation_id)] = float(iou)
            else:
                fp_c += 1
        return hits, fp_c

    tot_gt = 0
    both_mv = rgb_only_mv = th_only_mv = missed_both_mv = 0
    rec_by_mv = rec_by_mm = add_rec_mv_plus_mm = mr25_lost_after_rgb = 0
    box_imp = box_deg = box_same = 0
    crossed_25_to_50 = dropped_50_to_25 = 0
    fp_single_th = fp_mr25 = fp_rgb = fp_mv_mm = 0
    iou_deltas: list[float] = []

    for iid in image_ids:
        gts = list(gts_by_img.get(iid, []))
        tot_gt += len(gts)
        h_st, f_st = _hit_iou_map(single_th_op, iid, gts, 0.25)
        h_mr25, f_mr25 = _hit_iou_map(mv_th_mr25_op, iid, gts, 0.25)
        h_rgb, f_rgb = _hit_iou_map(rgb_branch_op, iid, gts, 0.25)
        h_smm, _ = _hit_iou_map(single_mm_op, iid, gts, 0.25)
        h_f, f_f = _hit_iou_map(mv_mm_op, iid, gts, 0.25)

        fp_single_th += f_st
        fp_mr25 += f_mr25
        fp_rgb += f_rgb
        fp_mv_mm += f_f

        for gt in gts:
            aid = int(gt.annotation_id)
            in_st = aid in h_st
            in_mr25 = aid in h_mr25
            in_rgb = aid in h_rgb
            in_smm = aid in h_smm
            in_f = aid in h_f

            if in_mr25 and in_rgb:
                both_mv += 1
            elif in_rgb and not in_mr25:
                rgb_only_mv += 1
            elif in_mr25 and not in_rgb:
                th_only_mv += 1
            else:
                missed_both_mv += 1

            if (not in_st) and in_mr25:
                rec_by_mv += 1
            if (not in_st) and in_smm:
                rec_by_mm += 1
            if (not in_mr25) and in_f:
                add_rec_mv_plus_mm += 1
            if in_mr25 and (not in_f):
                mr25_lost_after_rgb += 1

            if in_mr25 and in_f:
                d_iou = h_f[aid] - h_mr25[aid]
                iou_deltas.append(d_iou)
                if d_iou > 0.02:
                    box_imp += 1
                elif d_iou < -0.02:
                    box_deg += 1
                else:
                    box_same += 1
                if h_mr25[aid] < 0.50 and h_f[aid] >= 0.50:
                    crossed_25_to_50 += 1
                elif h_mr25[aid] >= 0.50 and h_f[aid] < 0.50:
                    dropped_50_to_25 += 1

    return {
        "total_gt": int(tot_gt),
        "detected_both_mv_th_and_rgb": int(both_mv),
        "detected_rgb_only_vs_mr25": int(rgb_only_mv),
        "detected_mr25_thermal_only": int(th_only_mv),
        "missed_both": int(missed_both_mv),
        "recovered_by_mv_over_single_th": int(rec_by_mv),
        "recovered_by_single_mm_over_single_th": int(rec_by_mm),
        "additional_persons_recovered_over_mr25": int(add_rec_mv_plus_mm),
        "mr25_tps_lost_after_adding_rgb": int(mr25_lost_after_rgb),
        "boxes_improved_gt_0p02": int(box_imp),
        "boxes_degraded_gt_0p02": int(box_deg),
        "boxes_unchanged": int(box_same),
        "crossed_iou25_into_iou50": int(crossed_25_to_50),
        "dropped_iou50_to_iou25": int(dropped_50_to_25),
        "mean_iou_delta_vs_mr25_tp": round(float(np.mean(iou_deltas)), 4) if iou_deltas else 0.0,
        "fp_single_th": int(fp_single_th),
        "fp_mr25": int(fp_mr25),
        "fp_rgb_branch": int(fp_rgb),
        "fp_mv_mm": int(fp_mv_mm),
        "fp_delta_vs_mr25": int(fp_mv_mm - fp_mr25),
    }
