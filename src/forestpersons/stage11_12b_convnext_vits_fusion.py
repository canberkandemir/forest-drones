"""Stage 11.12B: ConvNeXt-Tiny + ViT-S Complementary Thermal Detection Fusion.

Controlled, zero-retraining fusion study combining the two fixed SHA-256 verified
thermal Dino U-Net backbones:
  - Model A (frozen winner): DINOv3 ViT-S/16 Web + DinoUNetInspired (16C.7)
  - Model B (CNN complement): DINOv3 ConvNeXt-Tiny Web + DinoUNetConvNeXtInspired (11.5)

Hard invariants:
  - Token-boundary split guard blocks all protected TEST partitions.
  - Exact FP32 probability maps preserved and spatially verified before fusion.
  - Unmatched ViT-S detections are preserved across all primary fusion methods
    (strict agreement is isolated strictly as a diagnostic control, Exp 10).
  - Frozen winner is never modified or promoted automatically.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .detection import box_iou
from .evaluation import (
    EvaluationGroundTruth,
    EvaluationPrediction,
    _match_predictions_at_iou,
    evaluate_froc_at_iou,
    evaluate_sar_detection_suite,
)
from .mr07_multimodal_fusion import match_cross_modal_detections
from .mr26_adaptive_postproc import extract_components_with_stats
from .segmentation.statistical_ablation import (
    apply_family_holm_correction,
    paired_bootstrap_with_effect_size,
)

_FORBIDDEN_SPLIT_TOKENS: tuple[str, ...] = (
    "test1376",
    "protected_test900",
    "airesq",
    "test.json",
    "test",
    "f0",
    "f1",
    "f2",
    "f3",
    "f4",
    "f5",
    "f6",
    "f7",
    "f9",
    "f11",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_stage11_12b_split_allowed(split_name: str, scene: str | None = None) -> None:
    """Hard token-boundary guard blocking protected TEST splits and AOS TEST flights."""

    haystacks = [str(split_name).lower()]
    if scene is not None:
        haystacks.append(str(scene).lower())
    for text in haystacks:
        for tok in _FORBIDDEN_SPLIT_TOKENS:
            if tok == "test":
                cleaned = re.sub(r"\bnon[-_]?test\b", "", text)
                if re.search(r"(?<![a-z0-9])test(?![a-z0-9])", cleaned):
                    raise PermissionError(f"Blocked forbidden TEST split token '{tok}' in '{text}'")
            elif re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", text):
                raise PermissionError(f"Blocked forbidden split token '{tok}' in '{text}'")


def verify_prob_map_spatial_alignment(
    probs_a: np.ndarray,
    keys_a: Sequence[Any],
    probs_b: np.ndarray,
    keys_b: Sequence[Any],
    *,
    sizes_a: Sequence[tuple[int, int]] | None = None,
    sizes_b: Sequence[tuple[int, int]] | None = None,
    fg_thr: float = 0.30,
) -> dict[str, Any]:
    """Verify exact FP32 shape/key/size alignment and compute pixelwise complementarity."""

    if probs_a.dtype != np.float32 or probs_b.dtype != np.float32:
        raise TypeError(f"Expected float32 prob maps, got {probs_a.dtype} and {probs_b.dtype}")
    if probs_a.shape != probs_b.shape:
        raise ValueError(f"Shape mismatch: {probs_a.shape} vs {probs_b.shape}")
    ka = [str(k) for k in keys_a]
    kb = [str(k) for k in keys_b]
    if ka != kb:
        raise ValueError(f"Ordered key mismatch ({len(ka)} vs {len(kb)})")
    if sizes_a is not None and sizes_b is not None:
        if list(sizes_a) != list(sizes_b):
            raise ValueError("Source image (width, height) ordering mismatch between models")
    if not (np.all(np.isfinite(probs_a)) and np.all(np.isfinite(probs_b))):
        raise ValueError("Non-finite probability value detected")

    # Pixelwise correlation & foreground overlap (sampled cleanly if huge)
    flat_a = probs_a.reshape(-1)
    flat_b = probs_b.reshape(-1)
    stride = max(1, flat_a.size // 4_000_000)
    sa = flat_a[::stride].astype(np.float64)
    sb = flat_b[::stride].astype(np.float64)
    corr = float(np.corrcoef(sa, sb)[0, 1]) if sa.std() > 1e-9 and sb.std() > 1e-9 else 0.0

    fg_a = probs_a >= fg_thr
    fg_b = probs_b >= fg_thr
    inter = int(np.sum(fg_a & fg_b))
    union = int(np.sum(fg_a | fg_b))
    sum_fg = int(np.sum(fg_a) + np.sum(fg_b))
    fg_iou = float(inter / union) if union > 0 else 1.0
    fg_dice = float((2.0 * inter) / sum_fg) if sum_fg > 0 else 1.0
    mean_abs_diff = float(np.mean(np.abs(probs_a - probs_b)))
    disagree_frac = float(np.mean(fg_a ^ fg_b))
    a_only_fg = int(np.sum(fg_a & (~fg_b)))
    b_only_fg = int(np.sum(fg_b & (~fg_a)))

    return {
        "n_images": int(probs_a.shape[0]),
        "map_shape": f"{probs_a.shape[1]}x{probs_a.shape[2]}",
        "dtype": "float32",
        "exact_key_parity": True,
        "warp_offset_px": 0.0,
        "pixel_pearson_r": round(corr, 5),
        "mean_abs_prob_diff": round(mean_abs_diff, 5),
        "fg_thr": float(fg_thr),
        "fg_iou": round(fg_iou, 5),
        "fg_dice": round(fg_dice, 5),
        "fg_disagree_frac": round(disagree_frac, 6),
        "vits_only_fg_px": a_only_fg,
        "cnx_only_fg_px": b_only_fg,
    }


def blend_prob_maps_fp32(
    p_vits: np.ndarray,
    p_cnx: np.ndarray,
    *,
    mode: str,
    w_vits: float = 0.60,
) -> np.ndarray:
    """Exact FP32 pixelwise probability-map fusion for spatially aligned maps."""

    a = np.asarray(p_vits, dtype=np.float32)
    b = np.asarray(p_cnx, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"Prob map shape mismatch: {a.shape} vs {b.shape}")
    if mode == "weighted":
        w = float(np.clip(w_vits, 0.0, 1.0))
        out = w * a + (1.0 - w) * b
    elif mode == "geom_mean":
        out = np.sqrt(np.clip(a, 0.0, 1.0) * np.clip(b, 0.0, 1.0))
    elif mode == "max":
        out = np.maximum(a, b)
    elif mode == "selective_low_conf":
        # Blend only where ViT-S is uncertain (0.05 <= p < 0.70); keep strong background & peak intact
        unc = (a >= 0.05) & (a < 0.70)
        w = float(np.clip(w_vits, 0.0, 1.0))
        out = np.where(unc, w * a + (1.0 - w) * b, a)
    else:
        raise ValueError(f"Unknown prob-map fusion mode: {mode}")
    return np.clip(out, 0.0, 1.0).astype(np.float32, copy=False)


def _weighted_box(b1: Sequence[float], b2: Sequence[float], w1: float, w2: float) -> list[float]:
    tot = max(float(w1) + float(w2), 1e-8)
    return [(float(w1) * float(b1[k]) + float(w2) * float(b2[k])) / tot for k in range(4)]


def _nms_dict_dets(dets: Sequence[dict[str, Any]], iou_thr: float = 0.50) -> list[dict[str, Any]]:
    if not dets:
        return []
    order = sorted(range(len(dets)), key=lambda i: float(dets[i]["confidence"]), reverse=True)
    kept: list[dict[str, Any]] = []
    for idx in order:
        cand = dets[idx]
        cb = [float(v) for v in cand["box"]]
        if all(float(box_iou(cb, [float(v) for v in k["box"]])) <= iou_thr for k in kept):
            kept.append(dict(cand))
    return kept


def fuse_thermal_pair_frame(
    vits_dets: Sequence[Mapping[str, Any]],
    cnx_dets: Sequence[Mapping[str, Any]],
    *,
    method: str,
    w_vits: float = 0.60,
    iou_match: float = 0.25,
    center_tol_px: float | None = 18.0,
    nms_iou: float = 0.50,
    rescue_floor: float = 0.99,
    rescue_scale: float = 0.995,
    protect_thr: float = 0.99,
    alpha_confirm: float = 0.20,
    loc_w_vits: float = 0.55,
) -> list[dict[str, Any]]:
    """Fuse aligned ViT-S and ConvNeXt-Tiny thermal detections on one frame.

    Primary methods (ALL preserve unmatched ViT-S detections):
      - ``nms_union`` (Exp 2): Pool ViT-S + ConvNeXt detections + NMS.
      - ``wbf`` (Exp 3): Weighted box fusion; unmatched ViT-S kept untouched;
        unmatched ConvNeXt discounted by ``(1 - w_vits)``.
      - ``vits_primary_rescue`` (Exp 4): Unmatched ViT-S preserved 100%; matched
        boosted modestly; high-conf unmatched ConvNeXt >= ``rescue_floor`` rescued.
      - ``loc_refine`` (Exp 5): ViT-S confidences 100% unchanged; matched boxes
        blended ``loc_w_vits * b_vits + (1 - loc_w_vits) * b_cnx``.
      - ``selective_low_conf`` (Exp 7): High-conf ViT-S (``>= protect_thr``) untouched;
        borderline ViT-S refined/boosted by ConvNeXt match; high-conf unmatched ConvNeXt rescued.

    Diagnostic control ONLY:
      - ``agree_only_ctrl`` (Exp 10): Require ViT-S ∧ ConvNeXt match (exposes recall loss).
    """

    vs = [{"box": [float(v) for v in d["box"]], "confidence": float(d["confidence"])} for d in vits_dets]
    cx = [{"box": [float(v) for v in d["box"]], "confidence": float(d["confidence"])} for d in cnx_dets]

    if method == "nms_union":
        pooled = [dict(d, source="vits") for d in vs] + [dict(d, source="cnx") for d in cx]
        return _nms_dict_dets(pooled, iou_thr=nms_iou)

    matched, un_v, un_c = match_cross_modal_detections(
        vs, cx, iou_thr=iou_match, max_center_dist_px=center_tol_px
    )
    out: list[dict[str, Any]] = []

    if method == "agree_only_ctrl":
        for i, j, _, _ in matched:
            pv, pc = vs[i]["confidence"], cx[j]["confidence"]
            box = _weighted_box(vs[i]["box"], cx[j]["box"], w_vits * max(pv, 1e-4), (1.0 - w_vits) * max(pc, 1e-4))
            out.append({"box": box, "confidence": math.sqrt(max(pv * pc, 0.0)), "source": "agree_both"})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return _nms_dict_dets(out, iou_thr=nms_iou)

    if method == "wbf":
        for i, j, _, _ in matched:
            pv, pc = vs[i]["confidence"], cx[j]["confidence"]
            wv = w_vits * max(pv, 1e-4)
            wc = (1.0 - w_vits) * max(pc, 1e-4)
            box = _weighted_box(vs[i]["box"], cx[j]["box"], wv, wc)
            sc = float(np.clip(w_vits * pv + (1.0 - w_vits) * pc, 0.0, 1.0))
            out.append({"box": box, "confidence": max(sc, pv * 0.995), "source": "both_wbf"})
        for i in un_v:
            out.append({"box": list(vs[i]["box"]), "confidence": vs[i]["confidence"], "source": "vits_only"})
        for j in un_c:
            pc = cx[j]["confidence"]
            out.append({"box": list(cx[j]["box"]), "confidence": float(pc * (1.0 - w_vits)), "source": "cnx_only"})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return _nms_dict_dets(out, iou_thr=nms_iou)

    if method == "vits_primary_rescue":
        for i, j, _, _ in matched:
            pv, pc = vs[i]["confidence"], cx[j]["confidence"]
            box = _weighted_box(vs[i]["box"], cx[j]["box"], loc_w_vits, 1.0 - loc_w_vits)
            sc = float(np.clip(pv + alpha_confirm * (1.0 - pv) * pc, 0.0, 1.0))
            out.append({"box": box, "confidence": sc, "source": "both_confirmed"})
        for i in un_v:
            out.append({"box": list(vs[i]["box"]), "confidence": vs[i]["confidence"], "source": "vits_preserved"})
        for j in un_c:
            pc = cx[j]["confidence"]
            if pc >= float(rescue_floor):
                out.append({"box": list(cx[j]["box"]), "confidence": float(np.clip(pc * rescue_scale, 0.0, 0.9999)), "source": "cnx_rescue"})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    if method == "loc_refine":
        for i, j, _, _ in matched:
            pv = vs[i]["confidence"]
            box = _weighted_box(vs[i]["box"], cx[j]["box"], loc_w_vits, 1.0 - loc_w_vits)
            # Confidence strictly identical to ViT-S!
            out.append({"box": box, "confidence": pv, "source": "both_loc_refined"})
        for i in un_v:
            out.append({"box": list(vs[i]["box"]), "confidence": vs[i]["confidence"], "source": "vits_preserved"})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    if method == "selective_low_conf":
        for i, j, _, _ in matched:
            pv, pc = vs[i]["confidence"], cx[j]["confidence"]
            if pv >= float(protect_thr):
                out.append({"box": list(vs[i]["box"]), "confidence": pv, "source": "vits_fast_path"})
            else:
                box = _weighted_box(vs[i]["box"], cx[j]["box"], loc_w_vits, 1.0 - loc_w_vits)
                sc = float(np.clip(pv + alpha_confirm * (1.0 - pv) * pc, 0.0, 1.0))
                out.append({"box": box, "confidence": sc, "source": "borderline_fused"})
        for i in un_v:
            out.append({"box": list(vs[i]["box"]), "confidence": vs[i]["confidence"], "source": "vits_preserved"})
        for j in un_c:
            pc = cx[j]["confidence"]
            if pc >= float(rescue_floor):
                out.append({"box": list(cx[j]["box"]), "confidence": float(np.clip(pc * rescue_scale, 0.0, 0.9999)), "source": "cnx_rescue"})
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    raise ValueError(f"Unknown thermal pair fusion method: {method}")


def extract_dets_from_prob_dict(
    prob_maps: Mapping[str, np.ndarray],
    source_sizes: Mapping[str, tuple[int, int]],
    *,
    mask_threshold: float = 0.30,
    min_area: int = 64,
    score_agg: str = "p90",
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for k, pm in prob_maps.items():
        sz = source_sizes[str(k)]
        cands = extract_components_with_stats(pm, image_id=str(k), source_size=sz, mask_threshold=float(mask_threshold))
        dets: list[dict[str, Any]] = []
        for c in cands:
            if c.mask_area_input_px < int(min_area):
                continue
            sc = float(c.score_p90 if score_agg == "p90" else (c.score_mean if score_agg == "mean" else c.score_max))
            dets.append({"box": [float(v) for v in c.box], "confidence": sc})
        dets.sort(key=lambda d: d["confidence"], reverse=True)
        out[str(k)] = dets
    return out


def select_atomic_threshold_at_iou(
    image_ids: Sequence[str],
    gt_by_id: Mapping[str, Sequence[EvaluationGroundTruth]],
    preds_by_id: Mapping[str, Sequence[EvaluationPrediction]],
    *,
    fp_budget: float = 0.425,
    iou_thr: float = 0.50,
) -> dict[str, Any]:
    scored: list[tuple[float, int, int]] = []
    tot_gt = 0
    for iid in image_ids:
        gts = list(gt_by_id.get(iid, []))
        tot_gt += len(gts)
        ev_p = sorted(preds_by_id.get(iid, []), key=lambda p: p.confidence, reverse=True)
        for pred, mgt, _ in _match_predictions_at_iou(gts, ev_p, iou_thr):
            scored.append((float(pred.confidence), 1 if mgt is not None else 0, 0 if mgt is not None else 1))
    scored.sort(key=lambda x: x[0], reverse=True)
    n_img = max(len(image_ids), 1)
    best = (0.0, 0.0, 1.01, 0, 0)
    tp = fp = i = 0
    while i < len(scored):
        cs = scored[i][0]
        while i < len(scored) and scored[i][0] >= cs - 1e-12:
            tp += scored[i][1]
            fp += scored[i][2]
            i += 1
        fpi = fp / n_img
        if fpi <= fp_budget + 1e-12:
            cand = (tp / max(tot_gt, 1), -fpi, cs, tp, fp)
            if cand > best:
                best = cand
    return {
        "recall": float(best[0]),
        "fp_per_image": float(-best[1]),
        "threshold": float(best[2]),
        "tp": int(best[3]),
        "fp": int(best[4]),
        "feasible_non_trivial": bool(best[2] < 1.005),
    }


def _hit_map(
    gts: Sequence[EvaluationGroundTruth],
    preds: Sequence[Mapping[str, Any]],
    iou_thr: float,
) -> tuple[dict[int, float], int]:
    iid = str(gts[0].image_id) if gts else ""
    ev_p = [EvaluationPrediction(iid, [float(v) for v in d["box"]], float(d["confidence"])) for d in preds]
    hits: dict[int, float] = {}
    fps = 0
    for _, mgt, iou in _match_predictions_at_iou(list(gts), ev_p, iou_thr):
        if mgt is not None:
            hits[int(mgt.annotation_id)] = float(iou)
        else:
            fps += 1
    return hits, fps


def evaluate_single_frame_suite(
    image_ids: Sequence[str],
    gt_by_id: Mapping[str, Sequence[EvaluationGroundTruth]],
    preds_by_id: Mapping[str, Sequence[EvaluationPrediction]],
    *,
    conf_threshold: float,
    primary_iou: float = 0.50,
    fp_budget: float = 0.425,
    baseline_op_preds: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
    group_by_id: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Evaluate COCO + SAR suite on single-frame thermal benchmarks (IR val600 / POP dev200)."""

    all_gts = [g for iid in image_ids for g in gt_by_id.get(iid, [])]
    all_preds = [p for iid in image_ids for p in preds_by_id.get(iid, [])]
    sar = evaluate_sar_detection_suite(
        all_gts, all_preds, list(image_ids), confidence_threshold=float(conf_threshold), fp_budgets=(0.425,)
    )
    froc75 = evaluate_froc_at_iou(all_gts, all_preds, list(image_ids), iou_threshold=0.75, fp_budgets=(0.425,))
    coco = sar["coco_standard"]
    ap_iou = sar["ap_by_iou"]
    op25 = sar["operating_by_iou"]["iou25"]
    op50 = sar["operating_by_iou"]["iou50"]
    op75 = sar["operating_by_iou"]["iou75"]
    f25 = sar["froc_by_iou"]["iou25"]["recall_at_fp_budgets"]
    f50 = sar["froc_by_iou"]["iou50"]["recall_at_fp_budgets"]
    f75 = froc75["recall_at_fp_budgets"]

    op_preds: dict[str, list[dict[str, Any]]] = {}
    per_img: dict[str, dict[str, float]] = {}
    vis_tot: dict[int, int] = {}
    vis_hit: dict[int, int] = {}
    grp_gt: dict[str, int] = {}
    grp_tp: dict[str, int] = {}
    grp_fp: dict[str, int] = {}
    grp_n: dict[str, int] = {}

    for iid in image_ids:
        gts = list(gt_by_id.get(iid, []))
        plist = [p for p in preds_by_id.get(iid, []) if p.confidence >= conf_threshold]
        op_v = [{"box": [float(v) for v in p.box], "confidence": float(p.confidence)} for p in plist]
        op_preds[iid] = op_v
        hits_p, fps_p = _hit_map(gts, op_v, primary_iou)
        tp_i = len(hits_p)
        per_img[iid] = {
            "tp": float(tp_i),
            "fp": float(fps_p),
            "n_gt": float(len(gts)),
            "recall": float(tp_i / len(gts)) if gts else 1.0,
        }
        for g in gts:
            if g.visibility_level is not None:
                vl = int(g.visibility_level)
                vis_tot[vl] = vis_tot.get(vl, 0) + 1
                if int(g.annotation_id) in hits_p:
                    vis_hit[vl] = vis_hit.get(vl, 0) + 1
        if group_by_id is not None:
            gk = str(group_by_id.get(iid, "unknown"))
            grp_gt[gk] = grp_gt.get(gk, 0) + len(gts)
            grp_tp[gk] = grp_tp.get(gk, 0) + tp_i
            grp_fp[gk] = grp_fp.get(gk, 0) + fps_p
            grp_n[gk] = grp_n.get(gk, 0) + 1

    decomp: dict[str, Any] = {}
    if baseline_op_preds is not None:
        tp_res = th_pres = th_lost = fp_base = fp_cur = fp_supp = fp_add = 0
        loc_imp = loc_deg = loc_same = 0
        diou_list: list[float] = []
        for iid in image_ids:
            gts = list(gt_by_id.get(iid, []))
            hb, fb = _hit_map(gts, baseline_op_preds.get(iid, []), primary_iou)
            hc, fc = _hit_map(gts, op_preds[iid], primary_iou)
            fp_base += fb
            fp_cur += fc
            if fc < fb:
                fp_supp += (fb - fc)
            elif fc > fb:
                fp_add += (fc - fb)
            for g in gts:
                aid = int(g.annotation_id)
                in_b, in_c = aid in hb, aid in hc
                if (not in_b) and in_c:
                    tp_res += 1
                elif in_b and (not in_c):
                    th_lost += 1
                elif in_b and in_c:
                    th_pres += 1
                    di = hc[aid] - hb[aid]
                    diou_list.append(di)
                    if di > 0.02:
                        loc_imp += 1
                    elif di < -0.02:
                        loc_deg += 1
                    else:
                        loc_same += 1
        decomp = {
            "tp_rescued_vs_vits": int(tp_res),
            "vits_preserved": int(th_pres),
            "vits_lost": int(th_lost),
            "fp_baseline_vits": int(fp_base),
            "fp_current": int(fp_cur),
            "fp_net_delta": int(fp_cur - fp_base),
            "fp_suppressed_count": int(fp_supp),
            "fp_added_count": int(fp_add),
            "loc_improved_gt_0p02": int(loc_imp),
            "loc_degraded_gt_0p02": int(loc_deg),
            "loc_unchanged": int(loc_same),
            "mean_iou_delta_vs_vits": round(float(np.mean(diou_list)), 4) if diou_list else 0.0,
        }

    op_p = op50 if primary_iou >= 0.45 else op25
    vis_rec = {f"R{vl}": round(vis_hit.get(vl, 0) / max(vis_tot[vl], 1), 5) for vl in sorted(vis_tot)}
    grp_stats = {
        gk: {
            "n_img": grp_n[gk],
            "n_gt": grp_gt[gk],
            "R": round(grp_tp[gk] / max(grp_gt[gk], 1), 5),
            "FP_img": round(grp_fp[gk] / max(grp_n[gk], 1), 5),
        }
        for gk in sorted(grp_n)
    }

    return {
        "conf_threshold": round(float(conf_threshold), 6),
        "AP": round(float(coco["AP"]), 5),
        "AP25": round(float(ap_iou["AP25"]), 5),
        "AP50": round(float(ap_iou["AP50"]), 5),
        "AP75": round(float(ap_iou["AP75"]), 5),
        "AR100": round(float(coco["AR@100"]), 5),
        "R25": round(float(op25["recall"]), 5),
        "R50": round(float(op50["recall"]), 5),
        "R75": round(float(op75["recall"]), 5),
        "P50": round(float(op50["precision"]), 5),
        "F1_50": round(float(op50["f1"]), 5),
        "FP50_img": round(float(op50["fp_per_image"]), 5),
        "FP25_img": round(float(op25["fp_per_image"]), 5),
        "fp_budget_ok": bool(float(op_p["fp_per_image"]) <= fp_budget + 1e-6),
        "FROC25_0425": round(float(f25.get("0.425", 0.0)), 5),
        "FROC50_0425": round(float(f50.get("0.425", 0.0)), 5),
        "FROC75_0425": round(float(f75.get("0.425", 0.0)), 5),
        "ctr_err_px": round(float(op_p.get("center_error_px_median") or 0.0), 3),
        "mean_matched_iou": round(float(op_p.get("mean_matched_iou") or 0.0), 4),
        "vis_recalls": vis_rec,
        "group_stats": grp_stats,
        "op_preds": op_preds,
        "per_img": per_img,
        "decomp": decomp,
    }


def compute_image_level_holm_contrasts(
    eval_by_id: Mapping[str, Mapping[str, Any]],
    contrasts: Sequence[tuple[str, str, str, str]],
    *,
    n_resamples: int = 5000,
    seed: int = 20261210,
) -> list[dict[str, Any]]:
    """Paired image-level bootstrap + Holm-Bonferroni for IR val600 / POP dev200."""

    rows: list[dict[str, Any]] = []
    for family, label, id_a, id_b in contrasts:
        pa = eval_by_id[id_a]["per_img"]
        pb = eval_by_id[id_b]["per_img"]
        iids = sorted(set(pa.keys()) & set(pb.keys()))
        for metric, fn in [
            ("recall", lambda d: float(d["recall"])),
            ("fp_per_img", lambda d: float(d["fp"])),
        ]:
            va = [fn(pa[k]) for k in iids]
            vb = [fn(pb[k]) for k in iids]
            res = paired_bootstrap_with_effect_size(
                va, vb, n_resamples=n_resamples, seed=seed, unit_label="image"
            )
            rows.append({
                "family": f"{family}_{metric}",
                "level": f"image_n{len(iids)}",
                "contrast": label,
                "sys_a": id_a,
                "sys_b": id_b,
                "metric": metric,
                "n_units": res["n_units"],
                "val_a": round(res["val_a"], 5),
                "val_b": round(res["val_b"], 5),
                "diff": round(res["diff"], 5),
                "ci_low": round(res["ci_low"], 5),
                "ci_high": round(res["ci_high"], 5),
                "cohens_dz": round(res["cohens_dz"], 4),
                "wins_a": res["wins_a"],
                "ties": res["ties"],
                "wins_b": res["wins_b"],
                "p_raw": round(res["p_raw"], 6),
                "p_exact_signflip": "",
            })
    return apply_family_holm_correction(rows, family_key="family", p_key="p_raw", alpha=0.05)
